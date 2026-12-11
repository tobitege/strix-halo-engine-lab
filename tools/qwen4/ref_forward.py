#!/usr/bin/env python3
"""Qwen4 MoE BF16 reference forward on the CPU (torch), read straight from the official release (HF names).

  ref_forward.py HF_DIR --prompts DIR_WITH_*.u32 --out GOLDEN_DIR [--gen 64] [--only NAME]
  ref_forward.py HF_DIR --prompts DIR --out DIR --teacher GEN_DIR [--ple-pack PACK.gguf]   (logits, TMLLOG01 spool)

Independent of tools/qwen4/convert.py: it reads the release tensors by their HF names and applies the math of the
shared Qwen exp family as the engine implements it (cited per block below). BF16 weights, float32 activations, greedy.
Writes per prompt NAME.gen.u32 (generated ids) and NAME.json (ids, top-1 logit, top-1 minus top-2 margin per step), and
manifest.json. A step whose margin is below ~1e-2 is a near tie: an engine with Q8_0 weights or BF16 activation
rounding may take the other branch there; that is not a defect by itself.

Math (engine file:line of the shared family):
- HC mix  tests/hip_hyper_mix_launcher_tests.hip:417-464, src/cuda/core/hc_wide_low_rank_body.inc:60-104:
  n_s = rms(W_s) * (g+1); t = down . n / hc; low = silu(t); gate = sigmoid(up . low); x = sum_s n_s*gate_s / hc;
  inj = 2 sigmoid(inject . n / hc); after the block W_s += out * inj_s. Final mix (no inject) -> lm_head.
- PLE  (n-gram context: the token's own EOS does not cut it, an EOS predecessor does) src/ple_embedding_lookup.cpp:79-264, src/cuda/models/qwen/qwen_plemtp.cu:279-369 (dilation = ngram_size,
  src/hip_ple_launcher.hip:1811), before layer ple's attention mix.
- GDN  tests/hip_gdn_launcher_tests.hip:239-599 (release head order: value head j reads key head j // (v/k)).
- attention  src/hip_indexed_attention_launcher.hip:880-1038 (q|gate per head, rotate-half RoPE on the first
  rotary dims, blocked GQA, sigmoid output gate); the indexer selects every token while visible <= budget/ratio*ratio
  + ratio - 1 (2051 here), so it is not evaluated for the short golden prompts (refused above that).
- MoE  tests/hip_moe_route_launcher_tests.hip:281-384 (softmax, top-k, renormalised), shared expert with sigmoid gate.
"""
import argparse
import bisect
import hashlib
import json
import math
import os
import struct
import sys
import time

import torch
from safetensors import safe_open

torch.set_grad_enabled(False)
F = torch.float32
LM = "model.language_model."


class Weights:
    def __init__(self, hf_dir):
        idx = json.load(open(os.path.join(hf_dir, "model.safetensors.index.json")))["weight_map"]
        self.where = idx
        self.dir = hf_dir
        self.files = {}
        self.cache = {}

    def _f(self, name):
        fn = self.where[name]
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(self.dir, fn), framework="pt")
        return self.files[fn]

    def get(self, name, keep=True):
        if name in self.cache:
            return self.cache[name]
        t = self._f(name).get_tensor(name)
        t = t.to(F) if t.dtype in (torch.bfloat16, torch.float16) else t
        if keep:
            self.cache[name] = t
        return t

    def expert(self, name, e):
        return self._f(name).get_slice(name)[e].to(F)


def rms(x, eps):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def silu(x):
    return x * torch.sigmoid(x)


class PackPle:
    """PLE n-gram rows read from a pack's per_layer_token_embd.weight (BF16 / Q5_1 / Q8_0 / IQ4_NL, dequantized with the
    ggml reference formulas) in place of the release shards: the reference then sees the same table values as an
    engine run on that pack, so a logit comparison measures the forward math alone."""

    def __init__(self, path):
        import importlib.util
        import numpy as np
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("qwen4_convert", os.path.join(here, "convert.py"))
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        gtype, shape, off = conv.gguf_index(path)["per_layer_token_embd.weight"]
        self.rows, self.dim = shape
        q = conv.ggml_ref_quant
        blk = {conv.GGML_BF16: (1, 2), conv.GGML_Q5_1: (32, 24), conv.GGML_Q8_0: (32, 34), conv.GGML_IQ4_NL: (32, 18)}
        if gtype not in blk or self.dim % blk[gtype][0]:
            raise RuntimeError("unsupported PLE table type %d / dim %d in %s" % (gtype, self.dim, path))
        self.row_bytes = self.dim // blk[gtype][0] * blk[gtype][1]
        if gtype == conv.GGML_BF16:
            self.deq = lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).to(F)
        elif gtype == conv.GGML_Q8_0:  # value = int8 code x fp16 scale (exact in float32)
            def deq(raw):
                b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
                d = b[:, :2].copy().view(np.float16).astype(np.float32)
                return torch.from_numpy((b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(-1).copy())
            self.deq = deq
        else:
            fn = q.dequant_q5_1 if gtype == conv.GGML_Q5_1 else q.dequant_iq4_nl
            self.deq = lambda raw: torch.from_numpy(np.asarray(fn(raw, 1, self.dim), np.float32).reshape(-1).copy())
        self.type, self.off, self.f = conv.TYPE_NAMES[gtype], off, open(path, "rb")
        self.path = os.path.abspath(path)

    def row(self, r):
        if not 0 <= r < self.rows:
            raise RuntimeError("PLE row %d outside the pack table (%d rows)" % (r, self.rows))
        self.f.seek(self.off + r * self.row_bytes)
        return self.deq(self.f.read(self.row_bytes))


class Model:
    def __init__(self, hf_dir, ple_pack=None):
        self.ple_pack = PackPle(ple_pack) if ple_pack else None
        cfg = json.load(open(os.path.join(hf_dir, "config.json")))
        self.c = c = cfg.get("text_config", cfg)
        self.w = Weights(hf_dir)
        self.H, self.hc, self.eps = c["hidden_size"], c["hc_count"], c["rms_norm_eps"]
        self.kinds = ["attn" if t == "full_attention" else "gdn" for t in c["layer_types"]]
        self.ple_layer = c["ple_layer_ids"][0] - 1
        self.eos = c["eos_token_id"]
        rp = c.get("rope_parameters", {})
        self.rot = int(c["head_dim"] * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        self.theta = float(rp.get("rope_theta", 1e7))
        self.max_visible = c["indexer_budget"] + c["indexer_compress_ratio"] - 1
        e = LM + "layers.%d.ple.ple_embedding." % self.ple_layer
        self.mult = [int(x) for x in self.w.get(e + "layer_multipliers").tolist()]
        self.off = [int(x) for x in self.w.get(e + "ngram_heads_offsets").tolist()]
        self.voc = [int(x) for x in self.w.get(e + "ngram_heads_vocab_sizes").tolist()]
        # shard k starts at the sum of the earlier shards' rows (numeric order, as tools/qwen4/convert.py ple_table)
        self.shard_start = [0]
        k = 0
        while e + "ngram_embedding.shard_%d.weight" % k in self.w.where:
            name = e + "ngram_embedding.shard_%d.weight" % k
            self.shard_start.append(self.shard_start[-1] + self.w._f(name).get_slice(name).get_shape()[0])
            k += 1
        self.reset()

    def reset(self):
        self.tokens = []
        self.kv = {}
        self.gdn = {}
        self.ple_hist = None

    # --- hyper-connections ------------------------------------------------------------------------------------------
    def hc_mix(self, W, pfx, inject=True):
        """W [T, hc, H] -> block input x [T, H] (and inj [T, hc])."""
        T = W.shape[0]
        g = self.w.get(pfx + ".hc_norm.weight").view(self.hc, self.H) + 1.0
        n = rms(W, self.eps) * g
        nf = n.reshape(T, -1)
        t = nf @ self.w.get(pfx + ".input_mix_weight_down.weight").T / self.hc
        gate = torch.sigmoid(silu(t) @ self.w.get(pfx + ".input_mix_weight_up.weight").T).view(T, self.hc, self.H)
        x = (n * gate).sum(1) / self.hc
        inj = 2.0 * torch.sigmoid(nf @ self.w.get(pfx + ".block_inject_weight.weight").T / self.hc) if inject else None
        return x, inj

    # --- PLE ------------------------------------------------------------------------------------------------------
    def ple_rows(self, pos):
        # The token's own EOS does not cut its context; an EOS predecessor (or a position before the start) replaces
        # itself and every older one (src/ple_embedding_lookup.cpp context loop).
        g = self.c["ngram_size"]
        ctx = [self.tokens[pos]] + [self.tokens[pos - i] if pos - i >= 0 else self.eos for i in range(1, g)]
        for i in range(1, g):
            if ctx[i] == self.eos:
                ctx[i:] = [self.eos] * (g - i)
                break
        rows = []
        M = (1 << 64) - 1
        heads = self.c["heads_per_ngram"]
        for n in range(2, self.c["ngram_size"] + 1):
            mixed = 0
            for i in range(n):
                mixed ^= (ctx[i] * self.mult[i]) & M
            for slot in range(heads):
                h = (n - 2) * heads + slot
                rows.append(mixed % self.voc[h] + self.off[h])
        return rows

    def ple_gather(self, rows):
        if self.ple_pack is not None:
            return torch.cat([self.ple_pack.row(r) for r in rows])
        e = LM + "layers.%d.ple.ple_embedding.ngram_embedding.shard_" % self.ple_layer
        out = []
        for r in rows:
            if not 0 <= r < self.shard_start[-1]:
                raise RuntimeError("PLE row %d outside the release table (%d rows)" % (r, self.shard_start[-1]))
            s = bisect.bisect_right(self.shard_start, r) - 1
            k = r - self.shard_start[s]
            name = e + "%d.weight" % s
            out.append(self.w._f(name).get_slice(name)[k:k + 1].to(F)[0])
        return torch.cat(out)

    def ple(self, W, pos0):
        p = LM + "layers.%d.ple." % self.ple_layer
        T, hc, H = W.shape
        e = torch.stack([self.ple_gather(self.ple_rows(pos0 + t)) for t in range(T)])
        K = (e @ self.w.get(p + "key_proj.weight").T).view(T, hc, H)
        V = e @ self.w.get(p + "value_proj.weight").T
        nk = rms(K, self.eps) * (self.w.get(p + "norm_key.weight").view(hc, H) + 1)
        nq = rms(W, self.eps) * (self.w.get(p + "norm_query.weight").view(hc, H) + 1)
        score = (nk * nq).sum(-1) / math.sqrt(H)
        gs = torch.sigmoid(torch.sign(score) * torch.sqrt(torch.clamp(score.abs(), min=1e-6)))  # [T, hc]
        C = rms(V[:, None, :] * gs[:, :, None], self.eps) * (self.w.get(p + "norm_conv.weight").view(hc, H) + 1)
        C = C.reshape(T, hc * H)
        k = self.c["ple_conv_kernel_size"]
        dil = self.c["ngram_size"]
        span = (k - 1) * dil
        if self.ple_hist is None:
            self.ple_hist = torch.zeros(span, hc * H)
        seq = torch.cat([self.ple_hist, C])
        wconv = self.w.get(p + "conv1d.weight")[:, 0, :]  # [ch, k], tap k-1 = current
        conv = torch.zeros(T, hc * H)
        for tap in range(k):
            lag = (k - 1 - tap) * dil
            conv += seq[span - lag:span - lag + T] * wconv[:, tap]
        self.ple_hist = seq[-span:]
        return W + V[:, None, :] * gs[:, :, None] + silu(conv.view(T, hc, H))

    # --- GDN --------------------------------------------------------------------------------------------------------
    def gdn_block(self, x, i):
        c = self.c
        p = LM + "layers.%d.linear_attn." % i
        T = x.shape[0]
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], \
            c["linear_value_head_dim"]
        qkv = x @ self.w.get(p + "in_proj_qkv.weight").T
        z = x @ self.w.get(p + "in_proj_z.weight").T
        b = x @ self.w.get(p + "in_proj_b.weight").T
        a = x @ self.w.get(p + "in_proj_a.weight").T
        kc = c["linear_conv_kernel_dim"]
        st = self.gdn.get(i)
        if st is None:
            st = {"conv": torch.zeros(kc - 1, qkv.shape[1]), "S": torch.zeros(nv, dk, dv)}
            self.gdn[i] = st
        seq = torch.cat([st["conv"], qkv])
        wc = self.w.get(p + "conv1d.weight")[:, 0, :]
        y = torch.zeros_like(qkv)
        for tap in range(kc):
            y += seq[tap:tap + T] * wc[:, tap]
        st["conv"] = seq[-(kc - 1):]
        y = silu(y)
        q = y[:, :nk * dk].view(T, nk, dk)
        k = y[:, nk * dk:2 * nk * dk].view(T, nk, dk)
        v = y[:, 2 * nk * dk:].view(T, nv, dv)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b)
        g = -torch.exp(self.w.get(p + "A_log")) * torch.nn.functional.softplus(a + self.w.get(p + "dt_bias"))
        rep = nv // nk
        kh = torch.arange(nv) // rep  # release order: value head j reads key head j // (v/k)
        S = st["S"]
        outs = []
        for t in range(T):
            qt, kt, vt = q[t][kh], k[t][kh], v[t]
            S = S * torch.exp(g[t])[:, None, None]
            kv = torch.einsum("hkv,hk->hv", S, kt)
            delta = (vt - kv) * beta[t][:, None]
            S = S + kt[:, :, None] * delta[:, None, :]
            outs.append(torch.einsum("hkv,hk->hv", S, qt))
        st["S"] = S
        o = torch.stack(outs)  # [T, nv, dv]
        o = rms(o, self.eps) * self.w.get(p + "norm.weight") * torch.sigmoid(z.view(T, nv, dv))
        return o.reshape(T, nv * dv) @ self.w.get(p + "out_proj.weight").T

    # --- attention --------------------------------------------------------------------------------------------------
    def rope(self, x, pos):
        r = self.rot
        half = r // 2
        inv = self.theta ** (-torch.arange(half, dtype=torch.float64) * 2 / r)
        ang = pos[:, None].to(torch.float64) * inv[None, :]
        cos, sin = torch.cos(ang).to(F)[:, None, :], torch.sin(ang).to(F)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:r]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., r:]], -1)

    def attn_block(self, x, i, pos0, pfx=None):
        c = self.c
        p = (pfx or LM + "layers.%d." % i) + "self_attn."
        T = x.shape[0]
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        qg = (x @ self.w.get(p + "q_proj.weight").T).view(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:]
        k = (x @ self.w.get(p + "k_proj.weight").T).view(T, nkv, hd)
        v = (x @ self.w.get(p + "v_proj.weight").T).view(T, nkv, hd)
        pos = torch.arange(pos0, pos0 + T)
        q = self.rope(rms(q, self.eps) * (self.w.get(p + "q_norm.weight") + 1), pos)
        k = self.rope(rms(k, self.eps) * (self.w.get(p + "k_norm.weight") + 1), pos)
        key = pfx or i
        K, Vc = self.kv.get(key, (torch.zeros(0, nkv, hd), torch.zeros(0, nkv, hd)))
        K, Vc = torch.cat([K, k]), torch.cat([Vc, v])
        self.kv[key] = (K, Vc)
        if K.shape[0] > self.max_visible:
            raise RuntimeError("context beyond the indexer no-op window: the reference does not select blocks")
        grp = nh // nkv
        Kh, Vh = K[:, torch.arange(nh) // grp], Vc[:, torch.arange(nh) // grp]  # blocked GQA
        s = torch.einsum("thd,shd->hts", q, Kh) / math.sqrt(hd)
        allp = torch.arange(K.shape[0])
        s = s.masked_fill(allp[None, None, :] > pos[None, :, None], float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(s, -1), Vh)
        o = o * torch.sigmoid(gate)
        return o.reshape(T, nh * hd) @ self.w.get(p + "o_proj.weight").T

    # --- MoE --------------------------------------------------------------------------------------------------------
    def on_route(self, pfx, ids, top):
        """Router tap (tools/qwen4/gate_capture.py records / replays / nudges here); the reference itself: unchanged."""
        return ids, top

    def expert_weights(self, pfx, e):
        """Expert-swap hook: (gate_up [2 ff, H], down [H, ff]) of expert e in block pfx. The reference reads the
        release BF16 values; tools/qwen4/expert_attr.py swaps in a pack's dequantized experts per layer."""
        m = pfx + "mlp."
        return self.w.expert(m + "experts.gate_up_proj", e), self.w.expert(m + "experts.down_proj", e)

    def moe(self, x, pfx):
        c = self.c
        m = pfx + "mlp."
        ff = c["moe_intermediate_size"]
        logits = x @ self.w.get(m + "gate.weight").T
        prob = torch.softmax(logits, -1)
        top, ids = torch.topk(prob, c["num_experts_per_tok"], -1)
        top = top / top.sum(-1, keepdim=True)
        ids, top = self.on_route(pfx, ids, top)
        out = torch.zeros_like(x)
        for e in torch.unique(ids).tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            gu, dn = self.expert_weights(pfx, e)
            h = x[rows] @ gu.T
            y = (silu(h[:, :ff]) * h[:, ff:]) @ dn.T
            out.index_add_(0, rows, y * top[rows, slot][:, None])
        s = m + "shared_expert."
        sh = (silu(x @ self.w.get(s + "gate_proj.weight").T) * (x @ self.w.get(s + "up_proj.weight").T)) @ \
            self.w.get(s + "down_proj.weight").T
        sh = sh * torch.sigmoid(x @ self.w.get(m + "shared_expert_gate.weight").T)
        return out + sh

    # --- forward ----------------------------------------------------------------------------------------------------
    def forward(self, ids, start=0, W=None, on_layer=None):
        """Appends ids, returns logits [T, vocab] of the new positions. start/W: resume a fresh one-call forward at
        block `start` from its input W (the state of the earlier blocks is not needed then); on_layer(i, W) sees
        every block's input (expert attribution caches)."""
        pos0 = len(self.tokens)
        self.tokens.extend(ids)
        if W is None:
            emb = self.w.get(LM + "embed_tokens.weight")
            x = emb[torch.tensor(ids)]
            W = x[:, None, :].repeat(1, self.hc, 1)
        for i, kind in enumerate(self.kinds):
            if i < start:
                continue
            if on_layer is not None:
                on_layer(i, W)
            src = LM + "layers.%d." % i
            if i == self.ple_layer:
                W = self.ple(W, pos0)
            h, inj = self.hc_mix(W, src + "attn_hyper_connection")
            out = self.attn_block(h, i, pos0) if kind == "attn" else self.gdn_block(h, i)
            W = W + out[:, None, :] * inj[:, :, None]
            h, inj = self.hc_mix(W, src + "mlp_hyper_connection")
            W = W + self.moe(h, src)[:, None, :] * inj[:, :, None]
        x, _ = self.hc_mix(W, LM + "hyper_connection_mixer", inject=False)
        return x @ self.w.get("lm_head.weight").T


def read_u32(path):
    b = open(path, "rb").read()
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


def write_spool(path, ids, logits):
    """include/strix/teacher_logit_spool.hpp TMLLOG01: header, inputs, one row per input but the last (u32 input,
    u64 position, vocab f32 logits predicting the next input), footer TMLEOF01 + row count."""
    rows, vocab = logits.shape
    if rows != len(ids) - 1:
        raise RuntimeError("teacher spool needs one row per input but the last")
    with open(path, "xb") as f:
        f.write(b"TMLLOG01" + struct.pack("<QQQ", vocab, rows, len(ids)) + struct.pack("<%dI" % len(ids), *ids))
        for p in range(rows):
            f.write(struct.pack("<IQ", ids[p], p) + logits[p].contiguous().to(F).numpy().astype("<f4").tobytes())
        f.write(b"TMLEOF01" + struct.pack("<Q", rows))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--only")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ple-pack", metavar="GGUF", help="read the PLE n-gram rows from this pack's table (its stored "
                    "type, dequantized) instead of the release shards")
    ap.add_argument("--teacher", metavar="DIR", help="teacher-forced logits instead of greedy ids: the inputs are "
                    "NAME.u32 + DIR/NAME.gen.u32; writes OUT/NAME.tml (the engine's TMLLOG01 spool, every row)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    m = Model(a.hf_dir, a.ple_pack)
    names = sorted(f[:-4] for f in os.listdir(a.prompts) if f.endswith(".u32") and not f.endswith(".gen.u32"))
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    if a.teacher:
        for name in names:
            t0 = time.time()
            ids = read_u32(os.path.join(a.prompts, name + ".u32")) + read_u32(os.path.join(a.teacher, name + ".gen.u32"))
            m.reset()
            write_spool(os.path.join(a.out, name + ".tml"), ids, m.forward(ids)[:-1])
            print("ref teacher %s: %d inputs, %.0f s" % (name, len(ids), time.time() - t0), flush=True)
        return 0
    man = {"tool": "tools/qwen4/ref_forward.py", "source": os.path.abspath(a.hf_dir), "gen": a.gen,
           "arith": "BF16 weights, float32 activations, greedy", "torch": torch.__version__, "prompts": []}
    for name in names:
        t0 = time.time()
        prompt = read_u32(os.path.join(a.prompts, name + ".u32"))
        m.reset()
        logits = m.forward(prompt)[-1]
        gen, steps = [], []
        for step in range(a.gen):
            v, ix = torch.topk(logits, 2)
            tok = int(ix[0])
            gen.append(tok)
            steps.append({"id": tok, "top1": float(v[0]), "margin": float(v[0] - v[1]), "second": int(ix[1])})
            if step + 1 < a.gen:
                logits = m.forward([tok])[-1]
        data = struct.pack("<%dI" % len(gen), *gen)
        open(os.path.join(a.out, name + ".gen.u32"), "wb").write(data)
        json.dump({"name": name, "prompt_sha256": hashlib.sha256(struct.pack("<%dI" % len(prompt), *prompt)).hexdigest(),
                   "gen": gen, "steps": steps}, open(os.path.join(a.out, name + ".json"), "w"), indent=0)
        ent = {"name": name, "file": name + ".gen.u32", "sha256": hashlib.sha256(data).hexdigest(),
               "min_margin": min(s["margin"] for s in steps), "seconds": round(time.time() - t0, 1)}
        man["prompts"].append(ent)
        print("ref %s: %d ids, min margin %.4f, %.0f s, first %s" % (name, len(gen), ent["min_margin"],
                                                                     ent["seconds"], gen[:8]), flush=True)
        json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
