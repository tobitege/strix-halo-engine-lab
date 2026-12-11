#!/usr/bin/env python3
"""Per-layer attribution of a pack's routed-expert quantization on chosen rows of one gate window (CPU, torch).

  expert_attr.py HF_DIR PACK.gguf --ids WINDOW.ids --rows 49,50,51 [--head-rows 64] [--layers 0-39] [--out J.json]

The BF16 reference (tools/qwen4/ref_forward.py) runs the window teacher-forced, free routing, and is compared with
  ALL    every block's experts read from PACK (dequantized with tools/weight/ggml_ref_quant.py),
  IN L   only block L's experts from PACK (the rest BF16): what that layer alone does,
  OUT L  every block from PACK but L (BF16): what restoring that layer alone removes.
Per row it prints KL(ref || arm) of the next-token distribution. Row r is position n - head_rows + r (the gate's spool
tail rows, tools/qwen4/gate_capture.py tail_positions). Each IN/OUT arm resumes at block L from a cached block input,
so a layer sweep costs about one forward per two layers. Only positions up to the last chosen row are run (causal).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "..", "weight"))
import ggml_ref_quant as q  # noqa: E402
import ref_forward as rf  # noqa: E402

# ggml type -> (block values, block bytes, dequantizer)
DEQ = {8: (32, 34, q.dequant_q8_0), 7: (32, 24, q.dequant_q5_1), 12: (256, 144, q.dequant_q4_k),
       13: (256, 176, q.dequant_q5_k), 14: (256, 210, q.dequant_q6_k), 20: (32, 18, q.dequant_iq4_nl),
       q.GGML_STRIX_H32_IQ4_NL: (32, 18, q.dequant_h32_iq4_nl)}


class PackExperts:
    """blk.L.ffn_{gate,up,down}_exps.weight of a GGUF pack, one expert at a time, as float32 torch tensors."""

    def __init__(self, path):
        import importlib.util
        spec = importlib.util.spec_from_file_location("qwen4_convert", os.path.join(_here, "convert.py"))
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        self.idx, self.f, self.types = conv.gguf_index(path), open(path, "rb"), {}

    def _one(self, name, e):
        gtype, shape, off = self.idx[name]
        if gtype not in DEQ:
            raise RuntimeError("%s: ggml type %d has no dequantizer" % (name, gtype))
        n, r, k = shape
        bv, bb, fn = DEQ[gtype]
        per = r * k // bv * bb
        self.f.seek(off + e * per)
        self.types[name] = gtype
        return torch.from_numpy(np.ascontiguousarray(fn(self.f.read(per), r, k), np.float32))

    def expert(self, layer, e):
        b = "blk.%d." % layer
        gu = torch.cat([self._one(b + "ffn_gate_exps.weight", e), self._one(b + "ffn_up_exps.weight", e)])
        return gu, self._one(b + "ffn_down_exps.weight", e)


class Swap(rf.Model):
    pack = None
    swapped = frozenset()

    def expert_weights(self, pfx, e):
        layer = int(pfx.rstrip(".").rsplit(".", 1)[1])
        if layer in self.swapped:
            return self.pack.expert(layer, e)
        return super().expert_weights(pfx, e)


def kl_rows(ref, arm):
    lp, lq = torch.log_softmax(ref.double(), -1), torch.log_softmax(arm.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).tolist()


def parse_layers(text, n):
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(i for i in out if 0 <= i < n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("pack")
    ap.add_argument("--ids", required=True, help="window token ids (whitespace-separated text, or u32)")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--head-rows", type=int, default=64)
    ap.add_argument("--layers", default="")
    ap.add_argument("--arms", default="IN,OUT")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    raw = open(a.ids, "rb").read()
    try:  # gate manifests store whitespace-separated ids; prompt dirs store u32
        ids = [int(t) for t in raw.decode("ascii").split()]
    except (UnicodeDecodeError, ValueError):
        ids = rf.read_u32(a.ids)
    rows = [int(r) for r in a.rows.split(",")]
    pos = [len(ids) - a.head_rows + r for r in rows]
    ids = ids[:max(pos) + 1]
    m = Swap(a.hf_dir)
    m.pack = PackExperts(a.pack)
    nl = len(m.kinds)
    layers = parse_layers(a.layers, nl) if a.layers else list(range(nl))
    res = {"tool": "tools/qwen4/expert_attr.py", "pack": os.path.abspath(a.pack), "ids": os.path.abspath(a.ids),
           "rows": rows, "positions": pos, "arms": {}}

    def run(swapped, start=0, W=None, cache=None):
        m.reset()
        m.swapped = frozenset(swapped)
        t0 = time.time()
        hook = (lambda i, Wi: cache.__setitem__(i, Wi.clone())) if cache is not None else None
        z = m.forward(ids, start=start, W=W, on_layer=hook)[pos]
        return z, time.time() - t0

    def report(tag, z, dt):
        kl = kl_rows(ref, z)
        res["arms"][tag] = {"kl": kl, "top1": z.argmax(-1).tolist(), "seconds": round(dt, 1)}
        print("%-8s %s  top1 %s  %.0f s" % (tag, " ".join("%.4f" % v for v in kl), z.argmax(-1).tolist(), dt),
              flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)

    cref, call = {}, {}
    ref, dt = run((), cache=cref)
    res["ref_top1"] = ref.argmax(-1).tolist()
    p = torch.softmax(ref.double(), -1)
    res["ref_top2"] = [[float(v) for v in r] for r in torch.topk(p, 2, -1).values]
    print("REF      top1 %s top2 probs %s  %.0f s" % (res["ref_top1"], res["ref_top2"], dt), flush=True)
    z, dt = run(range(nl), cache=call)
    report("ALL", z, dt)
    res["types"] = {k: v for k, v in sorted(m.pack.types.items())}
    for arm in a.arms.split(","):
        for L in layers:
            if arm == "IN":
                z, dt = run([L], start=L, W=cref[L])
            else:
                z, dt = run([i for i in range(nl) if i != L], start=L, W=call[L])
            report("%s %d" % (arm, L), z, dt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
