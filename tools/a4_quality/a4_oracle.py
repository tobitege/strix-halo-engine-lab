#!/usr/bin/env python3
"""Host oracle of the W4A4 MoE activation policy (include/strix/lowprec/a4_policy.hpp), CPU only, numpy only.

For every model it reads, read-only, the checkpoint files already on the node:
  * the RMSNorm gain in front of the experts (safetensors BF16/F16/F32 or GGUF F32), the per-channel scale of the
    gate/up input;
  * the routed expert weights where they are stored in a format this script decodes (NVFP4: U8 E2M1 pairs + E4M3 per
    16 + outer scale; MXFP4: packed E2M1 low-first + E8M0 per 32; BF16/F16/F32). Other formats (EXL3 trellis, GGUF
    K-quants) use Gaussian weights of the model's shape (rotation makes the weight side near-Gaussian anyway; the
    activation side is what this oracle ranks).
Activations are synthetic, heavy tailed and declared: gate/up input x = gain * z, z rows Student-t(nu=4) at unit RMS,
plus one sink token in 64 with one channel x 30; down input h = silu(x Wg^T) * (x Wu^T) from those weights, in two
scenarios: `natural` (as computed) and `massive` (2 channels of h x 40, the massive-activation pattern of the down
input). No GPU, no network, no write outside --out.

Every variant quantises BOTH operands in the same basis (W4 per output column, A4 per token) and reports, per layer and
projection, the relative Frobenius error ||Y - Y_fp|| / ||Y_fp|| and the mean row cosine against the FP64 product.
Anchor: `nvfp4-g16` (E2M1 x E4M3 per 16 on both operands) is the class that passed FAST gate v2 on Inkling 2 Mini
prefill (docs/band-edges.md, inkling2-mini-cuda-w4a4-r2-prefill-fast); `a8g32` is the per-layer fallback.

usage: a4_oracle.py --model NAME --dir DIR [--layers 0,8,...] [--experts 4] [--tokens 256] [--out FILE.tsv]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys

import numpy as np

RNG = np.random.default_rng(1234)
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


# ---------------------------------------------------------------- readers (read-only)
class SafeTensors:
    def __init__(self, directory: str):
        self.dir = directory
        index = os.path.join(directory, "model.safetensors.index.json")
        self.map: dict[str, str] = {}
        if os.path.exists(index):
            self.map = json.load(open(index))["weight_map"]
        for path in glob.glob(os.path.join(directory, "*.safetensors")):
            if not os.path.exists(index):
                for key in self._header(path):
                    self.map.setdefault(key, os.path.basename(path))
        self._headers: dict[str, dict] = {}

    @staticmethod
    def _header(path: str) -> dict:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        h.pop("__metadata__", None)
        return h

    def meta(self, name: str):
        f = self.map.get(name)
        if f is None:
            return None
        path = os.path.join(self.dir, f)
        if path not in self._headers:
            self._headers[path] = self._header(path)
        m = self._headers[path].get(name)
        return (path, m) if m else None

    def raw(self, name: str) -> tuple[np.ndarray, str, list[int]]:
        path, m = self.meta(name)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            a, b = m["data_offsets"]
            fh.seek(8 + n + a)
            buf = fh.read(b - a)
        return np.frombuffer(buf, dtype=np.uint8), m["dtype"], m["shape"]

    def float(self, name: str) -> np.ndarray:
        buf, dtype, shape = self.raw(name)
        if dtype == "BF16":
            v = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            v = buf.view(np.float16).astype(np.float32)
        elif dtype == "F32":
            v = buf.view(np.float32)
        elif dtype == "F8_E4M3":
            v = e4m3(buf)
        else:
            raise ValueError(f"{name}: dtype {dtype}")
        return v.reshape(shape).astype(np.float64)

    def names(self):
        return self.map.keys()


def e4m3(u8: np.ndarray) -> np.ndarray:
    u = u8.astype(np.int32)
    s = np.where(u & 0x80, -1.0, 1.0)
    e = (u >> 3) & 0xF
    m = u & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (s * v).astype(np.float32)


def e2m1_pairs(u8: np.ndarray) -> np.ndarray:
    lo = u8 & 0xF
    hi = u8 >> 4
    def dec(c):
        return np.where(c & 8, -1.0, 1.0) * E2M1[c & 7]
    out = np.empty(u8.shape[:-1] + (u8.shape[-1] * 2,), dtype=np.float64)
    out[..., 0::2] = dec(lo)
    out[..., 1::2] = dec(hi)
    return out


class Gguf:
    """Minimal GGUF v3 reader: tensor infos + F32/F16 tensors (the norms)."""
    TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, path: str):
        self.path = path
        fh = open(path, "rb")
        assert fh.read(4) == b"GGUF"
        _ver, n_t, n_kv = struct.unpack("<IQQ", fh.read(20))
        self.kv = {}
        for _ in range(n_kv):
            k = self._str(fh)
            self.kv[k] = self._val(fh, struct.unpack("<I", fh.read(4))[0])
        align = int(self.kv.get("general.alignment", 32))
        self.tensors = {}
        for _ in range(n_t):
            name = self._str(fh)
            nd = struct.unpack("<I", fh.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", fh.read(8 * nd))
            t, off = struct.unpack("<IQ", fh.read(12))
            self.tensors[name] = (list(dims), t, off)
        pos = fh.tell()
        self.base = (pos + align - 1) // align * align
        fh.close()

    @staticmethod
    def _str(fh):
        n = struct.unpack("<Q", fh.read(8))[0]
        return fh.read(n).decode("utf-8", "replace")

    def _val(self, fh, t):
        if t == 8:
            return self._str(fh)
        if t == 9:
            et, n = struct.unpack("<IQ", fh.read(12))
            return [self._val(fh, et) for _ in range(n)]
        f = self.TYPES[t]
        return struct.unpack("<" + f, fh.read(struct.calcsize(f)))[0]

    def float(self, name):
        dims, t, off = self.tensors[name]
        n = int(np.prod(dims))
        with open(self.path, "rb") as fh:
            fh.seek(self.base + off)
            if t == 0:
                v = np.frombuffer(fh.read(4 * n), dtype=np.float32)
            elif t == 1:
                v = np.frombuffer(fh.read(2 * n), dtype=np.float16)
            else:
                raise ValueError(f"{name}: ggml type {t}")
        return v.astype(np.float64).reshape(list(reversed(dims)))


# ---------------------------------------------------------------- quantisers (bit rules of the policy header)
def fwht(x: np.ndarray, block: int) -> np.ndarray:
    """Orthonormal Sylvester Hadamard over consecutive blocks of the last axis (a4_tiles::fwht128 for block 128)."""
    if block <= 1:
        return x
    shp = x.shape
    y = x.reshape(-1, shp[-1] // block, block).copy()
    h = 1
    while h < block:
        y = y.reshape(y.shape[0], y.shape[1], -1, 2, h)
        a = y[:, :, :, 0, :].copy()
        b = y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :] = a + b
        y[:, :, :, 1, :] = a - b
        y = y.reshape(y.shape[0], y.shape[1], block)
        h *= 2
    return (y / np.sqrt(block)).reshape(shp)


def int4_groups(x: np.ndarray, group: int, clip: float = 1.0, qmax: int = 7) -> np.ndarray:
    shp = x.shape
    g = x.reshape(-1, group)
    amax = np.abs(g).max(axis=1, keepdims=True) * clip
    step = np.where(amax == 0, 1.0, amax / qmax)
    return (np.clip(np.rint(g / step), -qmax, qmax) * step).reshape(shp)


CLIP_GRID = np.array([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6])


def int4_groups_mse(x: np.ndarray, group: int, qmax: int = 7) -> np.ndarray:
    """Load-time clip search (iu4a4_rot mse_clip rule): per group the first ratio with the least squared error."""
    shp = x.shape
    g = x.reshape(-1, group)
    amax = np.abs(g).max(axis=1, keepdims=True)
    best = None
    best_err = None
    for r in CLIP_GRID:
        step = np.where(amax == 0, 1.0, amax * r / qmax)
        q = np.clip(np.rint(g / step), -qmax, qmax) * step
        err = ((q - g) ** 2).sum(axis=1, keepdims=True)
        if best is None:
            best, best_err = q, err
        else:
            take = err < best_err
            best = np.where(take, q, best)
            best_err = np.where(take, err, best_err)
    return best.reshape(shp)


def e4m3_round(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 2.0 ** -9, 448.0)
    e = np.floor(np.log2(v))
    e = np.maximum(e, -6)
    q = 2.0 ** (e - 3)
    return np.rint(v / q) * q


def nvfp4_groups(x: np.ndarray, group: int = 16) -> np.ndarray:
    shp = x.shape
    g = x.reshape(-1, group)
    amax = np.abs(g).max(axis=1, keepdims=True)
    outer = max(np.abs(x).max() / (448.0 * 6.0), 1e-30)
    scale = e4m3_round(np.where(amax == 0, 1.0, amax / 6.0) / outer) * outer
    a = np.abs(g) / scale
    idx = np.abs(a[..., None] - E2M1).argmin(axis=-1)
    return (np.sign(g) * E2M1[idx] * scale).reshape(shp)


# variant: (name, rotation block, A rule, W rule, smoothing alpha or None)
VARIANTS = [
    ("a8g32", 0, ("int", 32, 1.0, 127), ("int", 32, False), None),
    ("a4g64", 0, ("int", 64, 1.0, 7), ("int", 64, False), None),
    ("a4g32", 0, ("int", 32, 1.0, 7), ("int", 32, False), None),
    ("h32-g32", 32, ("int", 32, 1.0, 7), ("int", 32, False), None),
    ("h64-g32", 64, ("int", 32, 1.0, 7), ("int", 32, False), None),
    ("h128-g64", 128, ("int", 64, 1.0, 7), ("int", 64, False), None),
    ("h128-g32", 128, ("int", 32, 1.0, 7), ("int", 32, False), None),
    ("h128-g32-wclip", 128, ("int", 32, 1.0, 7), ("int", 32, True), None),
    ("h128-g32-wclip-aclip", 128, ("int", 32, 0.9, 7), ("int", 32, True), None),
    ("h128-g32-wclip-smooth", 128, ("int", 32, 1.0, 7), ("int", 32, True), 0.5),
    ("h128-g16-wclip", 128, ("int", 16, 1.0, 7), ("int", 32, True), None),
    ("nvfp4-g16", 0, ("nvfp4", 16), ("nvfp4", 16), None),
]


def quant_a(x, rule):
    if rule[0] == "nvfp4":
        return nvfp4_groups(x, rule[1])
    return int4_groups(x, rule[1], rule[2], rule[3])


def quant_w(w, rule):
    if rule[0] == "nvfp4":
        return nvfp4_groups(w, rule[1])
    return int4_groups_mse(w, rule[1]) if rule[2] else int4_groups(w, rule[1])


def evaluate(x: np.ndarray, w: np.ndarray, variant) -> tuple[float, float]:
    """x [T, K], w [N, K]; Y = x w^T. Both operands quantised in the variant's basis."""
    _name, rot, arule, wrule, alpha = variant
    y_ref = x @ w.T
    xs, ws = x, w
    if alpha is not None:
        s = np.abs(x).max(axis=0) ** alpha / np.maximum(np.abs(w).max(axis=0), 1e-12) ** (1 - alpha)
        s = np.where(s > 0, s, 1.0)
        xs, ws = x / s, w * s
    if rot:
        xs, ws = fwht(xs, rot), fwht(ws, rot)
    qa = quant_a(xs, arule)
    y = qa @ quant_w(ws, wrule).T
    y_a = qa @ ws.T  # activation error alone (weights in FP, same basis)
    nref = max(np.linalg.norm(y_ref), 1e-30)
    rel = float(np.linalg.norm(y - y_ref) / nref)
    rel_a = float(np.linalg.norm(y_a - y_ref) / nref)
    cos = float(np.mean((y * y_ref).sum(1) / np.maximum(np.linalg.norm(y, axis=1) * np.linalg.norm(y_ref, axis=1), 1e-30)))
    return rel, rel_a, cos


def kurtosis(x):
    v = x.reshape(-1)
    m = v.mean()
    s2 = ((v - m) ** 2).mean()
    return float(((v - m) ** 4).mean() / max(s2 * s2, 1e-30))


# ---------------------------------------------------------------- model adapters
def silu(v):
    return v / (1.0 + np.exp(-np.clip(v, -60.0, 60.0)))


def synth_x(gain: np.ndarray, tokens: int) -> np.ndarray:
    k = gain.shape[0]
    z = RNG.standard_t(4, size=(tokens, k))
    z /= np.sqrt((z ** 2).mean(axis=1, keepdims=True))
    z[::64, RNG.integers(0, k)] *= 30.0
    return z * gain


def gaussian_w(n, k):
    return RNG.standard_normal((n, k)) / np.sqrt(k)


def model_layers(args):
    """Yields (layer, gain [K], [(wg [I,K], wu [I,K], wd [K,I])...], weight_source)."""
    name = args.model
    if args.gguf:
        g = Gguf(args.gguf)
        n_layers = max(int(m.group(1)) for t in g.tensors if (m := re.match(r"blk\.(\d+)\.", t))) + 1
        layers = args.layer_list or sorted({0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1})
        for L in layers:
            norm = next((t for t in (f"blk.{L}.post_attention_norm.weight", f"blk.{L}.ffn_norm.weight",
                                     f"blk.{L}.hc_ffn_norm.weight") if t in g.tensors), None)
            gate = g.tensors.get(f"blk.{L}.ffn_gate_exps.weight")
            if norm is None or gate is None:
                continue
            gain = g.float(norm).reshape(-1)
            k = gate[0][0]
            if gain.shape[0] != k and gain.shape[0] % k == 0:
                # hyper-connection norm over C copies of the stream: per-channel RMS of the copies (declared proxy)
                gain = np.sqrt((gain.reshape(-1, k) ** 2).mean(axis=0))
            inter = gate[0][1] if gate else args.inter
            ex = [(gaussian_w(inter, gain.shape[0]), gaussian_w(inter, gain.shape[0]), gaussian_w(gain.shape[0], inter))
                  for _ in range(args.experts)]
            yield L, gain, ex, "gaussian(gguf shapes)"
        return
    st = SafeTensors(args.dir)
    names = list(st.names())
    norm_re = re.compile(args.norm_regex)
    layer_of = {}
    for t in names:
        m = norm_re.search(t)
        if m:
            layer_of[int(m.group(1))] = t
    n_layers = max(layer_of) + 1
    layers = args.layer_list or sorted({min(layer_of), n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1})
    for L in layers:
        if L not in layer_of:
            continue
        gain = st.float(layer_of[L])
        k = gain.shape[0]
        ex, src = [], "gaussian"
        try:
            ex, src = decode_experts(st, names, L, k, args)
        except Exception as error:  # noqa: BLE001 - fall back to declared Gaussian weights
            print(f"# {name} L{L}: expert decode skipped ({error})", file=sys.stderr)
        if not ex:
            ex = [(gaussian_w(args.inter, k), gaussian_w(args.inter, k), gaussian_w(k, args.inter)) for _ in range(args.experts)]
        yield L, gain, ex, src


def decode_experts(st, names, L, k, args):
    pick = RNG.choice(args.n_experts, size=args.experts, replace=False) if args.n_experts else range(args.experts)
    # Inkling 2: stacked NVFP4 w13 [E, 2I(out), K/2] / w2 [E, K(out), I/2]
    w13 = next((t for t in names if re.search(rf"layers\.{L}\.mlp\.experts\.w13_weight$", t)), None)
    if w13:
        base = w13[: -len("w13_weight")]
        out = []
        for e in pick:
            def nv(tag):
                buf, _dt, shape = st.raw(base + tag + "_weight")
                q = e2m1_pairs(buf.reshape(shape)[e])
                sb, _sdt, sshape = st.raw(base + tag + "_weight_scale")
                sc = e4m3(sb.reshape(sshape)[e]).astype(np.float64)
                return q * np.repeat(sc, 16, axis=-1)
            a = nv("w13")
            inter = a.shape[0] // 2
            out.append((a[:inter], a[inter:], nv("w2")))
        return out, "checkpoint nvfp4 (outer scale dropped: cancels in rel error)"
    # ERNIE: per-expert MXFP4 I8 packed + E8M0 per 32; w1 gate, w3 up, w2 down
    w1 = f"{args.prefix}layers.{L}.block_sparse_moe.experts.0.w1.weight"
    if st.meta(w1):
        out = []
        for e in pick:
            def mx(tag):
                nm = f"{args.prefix}layers.{L}.block_sparse_moe.experts.{e}.{tag}.weight"
                buf, _dt, shape = st.raw(nm)
                q = e2m1_pairs(buf.reshape(shape))
                sb, _sdt, sshape = st.raw(nm + "_scale_inv")
                sc = 2.0 ** (sb.reshape(sshape).astype(np.float64) - 127.0)
                return q * np.repeat(sc, 32, axis=-1)
            out.append((mx("w1"), mx("w3"), mx("w2")))
        return out, "checkpoint mxfp4"
    for pat in (f"layers.{L}.mlp.experts.0.gate_proj.weight", f"layers.{L}.block_sparse_moe.experts.0.w1.weight"):
        t = next((n for n in names if n.endswith(pat)), None)
        if t and st.meta(t)[1]["dtype"] in ("BF16", "F16", "F32"):
            out = []
            for e in pick:
                stem = t.replace(".experts.0.", f".experts.{e}.")
                gp = stem
                up = stem.replace("gate_proj", "up_proj").replace(".w1.", ".w3.")
                dp = stem.replace("gate_proj", "down_proj").replace(".w1.", ".w2.")
                out.append((st.float(gp), st.float(up), st.float(dp)))
            return out, "checkpoint bf16"
    return [], "gaussian"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir")
    ap.add_argument("--gguf")
    ap.add_argument("--norm-regex", default=r"layers\.(\d+)\.(?:post_attention_layernorm|mlp_norm)\.weight$")
    ap.add_argument("--prefix", default="model.")
    ap.add_argument("--layers", default="")
    ap.add_argument("--experts", type=int, default=3)
    ap.add_argument("--n-experts", type=int, default=0)
    ap.add_argument("--inter", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--cols", type=int, default=512, help="output columns sampled per projection")
    ap.add_argument("--out", default="-")
    ap.add_argument("--acts", default="", help="captured gate/up input rows: PREFIX.L<layer>.f32, FP32 [T, hidden] "
                    "(a tap dump); replaces the synthetic rows of that layer")
    args = ap.parse_args()
    args.layer_list = [int(v) for v in args.layers.split(",") if v]
    out = sys.stdout if args.out == "-" else open(args.out, "w")
    print("model\tlayer\tproj\tscenario\tweights\tkurtosis\tvariant\trel_err\trel_err_a\tcosine", file=out)
    for L, gain, experts, src in model_layers(args):
        captured = f"{args.acts}.L{L}.f32" if args.acts else ""
        if captured and os.path.exists(captured):
            x = np.fromfile(captured, dtype=np.float32).astype(np.float64).reshape(-1, gain.shape[0])[: args.tokens]
        else:
            x = synth_x(gain, args.tokens)
        for wg, wu, wd in experts:
            cols = RNG.choice(wg.shape[0], size=min(args.cols, wg.shape[0]), replace=False)
            h = silu(x @ wg.T) * (x @ wu.T)
            hm = h.copy()
            hm[:, RNG.choice(h.shape[1], size=2, replace=False)] *= 40.0
            dcols = RNG.choice(wd.shape[0], size=min(args.cols, wd.shape[0]), replace=False)
            cases = [("gate_up", "natural", x, wg[cols]), ("down", "natural", h, wd[dcols]), ("down", "massive", hm, wd[dcols])]
            for proj, scen, a, w in cases:
                kt = kurtosis(a)
                for v in VARIANTS:
                    if v[1] and a.shape[1] % v[1]:
                        continue
                    rel, rel_a, cos = evaluate(a, w, v)
                    print(f"{args.model}\t{L}\t{proj}\t{scen}\t{src}\t{kt:.1f}\t{v[0]}\t{rel:.5f}\t{rel_a:.5f}\t{cos:.6f}",
                          file=out)
            out.flush()


if __name__ == "__main__":
    main()
