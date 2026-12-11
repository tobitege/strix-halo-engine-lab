#!/usr/bin/env python3
"""The Qwen4 reference forward (tools/qwen4/ref_forward.py) with every weight read from a GGUF pack, exactly as stored.

  pack_ref.py verify HF_DIR PACK.gguf [--match REGEX]     byte check: pack Q8_0 tensors == Q8_0(release) (see below)
  gate_capture.py ref HF_DIR --pack PACK.gguf --ple-pack PACK.gguf --ple-arms PK,PKF --arms PK,PKF ...

An engine run on a pack differs from the BF16 reference by (a) the pack's storage and (b) the engine's own arithmetic
(activation precision, accumulation order, KV / state formats). This model removes (b): it is the float32 reference
math on the pack's values, so KL(ref || this) is the pack's own error and KL(ref || engine) - KL(ref || this) is what
the implementation adds. Weights:
  - routed experts: read per expert from the pack and dequantized with tools/weight/ggml_ref_quant.py (any of the
    types in expert_attr.DEQ: Q4_K / Q5_K / Q6_K / Q8_0 / Q5_1 / IQ4_NL), the same reader as expert_attr.py;
  - PLE n-gram table: ref_forward.PackPle (the pack's per_layer_token_embd rows);
  - every other release matrix stored as Q8_0 in the pack: the release values through the ggml Q8_0 round trip
    (quantize_row_q8_0_ref then dequantize). The converter's layout changes are row selections and, for ssm_out,
    whole value-head column blocks (head dim % 32 == 0), so they never split a 32-value block: the round trip in the
    release layout gives the pack's values. `verify` proves the pack holds exactly Q8_0(release) byte for byte;
  - F32 / BF16 tensors of the pack (router, gains, conv, indexer, PLE projections) are the release values already.
"""
import argparse
import importlib.util
import os
import re
import sys

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import expert_attr  # noqa: E402
import ref_forward as rf  # noqa: E402


def _convert():
    spec = importlib.util.spec_from_file_location("qwen4_convert", os.path.join(_here, "convert.py"))
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    return conv


def q8_0_round_trip(t):
    """float32 [rows, K] -> the values ggml stores for it as Q8_0 (quantize_row_q8_0_ref + dequantize_row_q8_0):
    d = amax / 127 (float32), q = round half away from zero of x * (1 / d), value = q * fp16(d)."""
    rows, k = t.shape
    if k % 32:
        raise RuntimeError("Q8_0 round trip needs K %% 32 == 0 (K = %d)" % k)
    b = t.to(torch.float32).reshape(rows, k // 32, 32)
    d = b.abs().amax(-1) / torch.tensor(127, dtype=torch.float32)
    idv = torch.where(d != 0, 1 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
    v = b * idv[..., None]
    q = torch.sign(v) * torch.floor(v.abs() + 0.5) + 0.0  # + 0.0: an int8 code 0 dequantizes to +0, never -0
    return (q * d.half().float()[..., None]).reshape(rows, k)


def plan_sources(conv, hf_dir):
    """GGUF tensor name -> release tensor name, from the converter's own plan (the name map stays in one place).
    Tensors fed by several release tensors (the routed experts) and the PLE table are left out: they are read from the
    pack directly."""
    st = conv.base.SafeTensors(hf_dir)
    p_cls = conv.Plan
    last, pairs = [None], {}
    orig_src, orig_add = p_cls.src, p_cls.add

    def src(self, name):
        last[0] = orig_src(self, name)
        return last[0]

    def add(self, name, shape, gtype, producer):
        pairs[name] = (last[0], producer)
        return orig_add(self, name, shape, gtype, producer)

    p_cls.src, p_cls.add = src, add
    try:
        p, _ = conv.plan_main(st, conv.text_config(hf_dir), "q4_k")
    finally:
        p_cls.src, p_cls.add = orig_src, orig_add
    tc = conv.text_config(hf_dir)
    if tc["linear_value_head_dim"] % 32:  # ssm_out keeps whole value-head column blocks: they must not split a block
        raise RuntimeError("value head dim %d is not a multiple of the Q8_0 block" % tc["linear_value_head_dim"])
    return {k: v for k, v in pairs.items() if "_exps." not in k and k != "per_layer_token_embd.weight"}, p


def q8_sources(conv, hf_dir, idx):
    """Release names whose pack tensor is Q8_0; refuses a release tensor that feeds both a Q8_0 and another type."""
    pairs, _ = plan_sources(conv, hf_dir)
    q8, other = set(), set()
    for name, (src, _) in pairs.items():
        if name not in idx:
            raise RuntimeError("pack has no tensor %s" % name)
        (q8 if idx[name][0] == conv.GGML_Q8_0 else other).add(src)
    if q8 & other:
        raise RuntimeError("release tensors split across Q8_0 and other types: %s" % sorted(q8 & other)[:4])
    return q8


class PackWeights(rf.Weights):
    q8 = frozenset()

    def get(self, name, keep=True):
        if name in self.cache or name not in self.q8:
            return super().get(name, keep)
        t = q8_0_round_trip(super().get(name, keep=False))
        if keep:
            self.cache[name] = t
        return t


class PackModel(rf.Model):
    """ref_forward.Model on a pack's stored values (experts, PLE table, Q8_0 matrices)."""

    def __init__(self, hf_dir, pack):
        super().__init__(hf_dir, ple_pack=pack)
        conv = _convert()
        idx = conv.gguf_index(pack)
        w = PackWeights(hf_dir)
        w.q8 = frozenset(q8_sources(conv, hf_dir, idx))
        self.w, self.pack = w, expert_attr.PackExperts(pack)
        self.pack_path = os.path.abspath(pack)

    def expert_weights(self, pfx, e):
        return self.pack.expert(int(pfx.rstrip(".").rsplit(".", 1)[1]), e)


def verify(hf_dir, pack, match=None):
    """Every Q8_0 pack tensor (optionally only names matching `match`) against Q8_0 of the converter's producer
    output (release values in the pack layout). Returns (checked, mismatched names)."""
    conv = _convert()
    idx = conv.gguf_index(pack)
    pairs, _ = plan_sources(conv, hf_dir)
    bad, n = [], 0
    with open(pack, "rb") as f:
        for name, (_, prod) in pairs.items():
            gtype, shape, off = idx[name]
            if gtype != conv.GGML_Q8_0 or (match and not re.search(match, name)):
                continue
            k = shape[-1]
            ok = True
            f.seek(off)
            for chunk in prod():
                x = conv.base.as_f32(np.asarray(chunk)).reshape(-1, k)
                want = conv.base.quant_q8_0(x)
                if f.read(len(want)) != want:
                    ok = False
                    break
            n += 1
            if not ok:
                bad.append(name)
            print("%s %s" % ("ok  " if ok else "DIFF", name), flush=True)
    return n, bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("hf_dir")
    v.add_argument("pack")
    v.add_argument("--match")
    a = ap.parse_args(argv)
    n, bad = verify(a.hf_dir, a.pack, a.match)
    print("pack_ref verify: %d Q8_0 tensors, %d differ%s" % (n, len(bad), (": " + " ".join(bad[:8])) if bad else ""))
    return 1 if bad or not n else 0


if __name__ == "__main__":
    sys.exit(main())
