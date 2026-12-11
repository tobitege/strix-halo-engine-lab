#!/usr/bin/env python3
"""FAST gate v2 captures for a Qwen4 engine pack, with a native EXACT or external BF16 reference.

The engine cannot hold the BF16 file with its KV on one node, so the reference arms come from the CPU reference
(tools/qwen4/ref_forward.py) and are written in the engine's own capture formats; the engine arms replay the
reference's expert routes exactly as for an engine-vs-engine gate:

  ref     HF_DIR --manifest M --head-rows R --out OUT [--arms REF,NULL,NULLF] [--null L:SEED[:UNIT]] [--cases ...]
          one prefill per window (one router call per MoE layer, rows = the window) ->
            OUT/logits/<case>.<ARM>.bin   spool rows of the prompt tail (positions n-R .. n-2, records.read_spool)
            OUT/routes/<case>.<ARM>.rte   strix-route-file/v1 (REF and NULLF: free routes, after the null nudge)
            OUT/positions/<case>.positions  the engine's --teacher-logits-rows file
          REF free; NULL replays REF's routes then nudges every selected weight of layer L by one ulp; NULLF runs free
          with the same nudge. Site, seed, hashed direction and index order are the engine's STRIX_MOE_ROUTE_NULL
          (include/strix/moe/route_file.hpp) bit for bit. UNIT is the ulp: bf16 (default here) or f32 (the engine's).
          Why bf16 for this reference: gate v2's null is one ulp of the format the reference arithmetic rounds to
          (DS41: one BF16 ulp of the stream; Qwen3.8: one FP16 ulp of a residual element). This reference keeps
          FP32 activations from BF16 release weights and never rounds, so an FP32 ulp (2^-24 relative) is 2^16
          below the rounding of any BF16 implementation of the release; measured: free-run route weights move by
          RMS 7e-8, 0 route flips in 15 x 163840 slots, every window's null se 0 (q4_run gate). One BF16 ulp of
          the release dtype (2^-8 .. 2^-7 relative, same sign hash) is the documented unit; it is not a tuned size.
          --chunk-like ARM: when the engine splits a window into several router calls, the reference files take the
          call sequence of the engine's free arm routes/<case>.ARM.rte (same layers, consecutive rows per layer, the
          engine's call order), and NULL replays that file; run the engine's free arms first (they need nothing).
  engine  --bin BIN --model PACK --manifest M --out OUT [--head-rows R] [--cases ...] [--extra ARGS]
          prints the engine command of each candidate arm (Q4/Q4F: --profile exact, FAST/FASTF: --profile fast;
          Q4 and FAST replay REF's routes, Q4F and FASTF record their own).
          --prompt-route uses the automatic tiled scorer with all-row heads.
          --native-reference uses the same pack for REF, NULL and NULLF and emits the complete native FAST gate.
          Set the same prompt capability and lever environment on the server and on the emitted commands.
  check   OUT --case C --arm ARM   call structure of an engine route file vs REF and the per-row weight sums.

Then: python3 tools/strix-gate/gate_v2.py qual OUT --format spool-tail --manifest M --head-rows R --ref REF \
          --cand Q4 --null NULL --cand-free Q4F --null-free NULLF   (--tier turbo for the TURBO bars)
"""
import argparse
import json
import os
import pathlib
import re
import shlex
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools/strix-gate"), str(HERE)]

ROUTE_MAGIC = b"STXROUT1"
SPOOL_SELECTED, SPOOL_FOOTER = b"TMLLOG02", b"TMLEOF01"
M64 = (1 << 64) - 1
ENGINE_ARMS = {"Q4": ("exact", True), "Q4F": ("exact", False), "FAST": ("fast", True), "FASTF": ("fast", False)}


# --- the engine's null control (include/strix/moe/route_file.hpp route_mix64 / route_ulp_nudge) ---------------------
def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


NULL_UNITS = ("f32", "bf16")
BF16_DENORM_MIN = np.float32(2.0 ** -133)


def bf16_ulp(w):
    """The BF16 ulp at |w| as an FP32 power of two (8 significand bits): |w| in [2^(E-1), 2^E) -> 2^(E-8);
    zero and values below the BF16 normal range take the BF16 denorm min."""
    w = np.asarray(w, dtype=np.float32)
    _, e = np.frexp(w)
    step = np.maximum(np.ldexp(np.float32(1.0), e - 8).astype(np.float32), BF16_DENORM_MIN)
    return np.where(w == 0, BF16_DENORM_MIN, step).astype(np.float32)


def ulp_nudge(w, seed, index, unit="f32"):
    """One ulp up or down per weight; the sign of weight i is the hash of (index + i). unit f32: nextafter in FP32
    (the engine's STRIX_MOE_ROUTE_NULL); unit bf16: w +- the BF16 ulp at |w|, added exactly in FP32."""
    if unit not in NULL_UNITS:
        raise ValueError(f"null unit {unit!r}: one of {NULL_UNITS}")
    w = np.asarray(w, dtype=np.float32)
    up = np.array([(mix64(seed ^ mix64(index + i)) & 1) != 0 for i in range(w.size)]).reshape(w.shape)
    if unit == "f32":
        out = np.where(up, np.nextafter(w, np.float32(np.inf)), np.nextafter(w, np.float32(-np.inf)))
    else:
        step = bf16_ulp(w)
        out = np.where(up, w + step, w - step)
    out = out.astype(np.float32)
    return np.where(np.isfinite(out), out, w).astype(np.float32)


def parse_null(text, default_unit="bf16"):
    """LAYER[:SEED[:UNIT]] -> (layer, seed, unit); UNIT f32 or bf16 (default: the external reference's bf16)."""
    parts = text.split(":")
    layer, seed, unit = parts[0], parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else default_unit
    if len(parts) > 3 or not layer.isdigit() or (seed and not seed.isdigit()) or unit not in NULL_UNITS:
        raise ValueError(f"--null must be LAYER, LAYER:SEED or LAYER:SEED:UNIT (UNIT {'/'.join(NULL_UNITS)}), "
                         f"got {text!r}")
    return int(layer), int(seed or 0), unit


def null_unit(null):
    return null[2] if len(null) > 2 else "f32"


class RouteTap:
    """Record / replay / null of the expert routes, call by call, with the engine tap's order (replay, nudge, record)."""

    def __init__(self, replay=None, null=None, in_path=None, out_path=None):
        self.replay = list(replay) if replay is not None else None
        self.null = null
        self.in_path, self.out_path = in_path, out_path
        self.records, self.consumed, self.null_index, self.nudged, self.in_rows = [], 0, 0, 0, 0
        self.flips = {}   # layer -> [slots, ids, rows_changed] of the arm's own ids vs the replayed ones

    def on_call(self, layer, ids, weights):
        ids, weights = np.ascontiguousarray(ids, np.uint32), np.ascontiguousarray(weights, np.float32)
        if self.replay is not None:
            if self.consumed >= len(self.replay):
                raise RuntimeError("replay: more router calls than recorded")
            rl, ri, rw = self.replay[self.consumed]
            if rl != layer or ri.shape != ids.shape:
                raise RuntimeError(f"replay call {self.consumed}: layer {layer} shape {ids.shape}, "
                                   f"recorded layer {rl} shape {ri.shape}")
            d = np.array([ids.shape[1] - len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids, ri)], np.int64)
            f = self.flips.setdefault(layer, [0, 0, 0])
            f[0] += ids.size
            f[1] += int(d.sum())
            f[2] += int((d > 0).sum())
            ids, weights = ri.copy(), rw.copy()
            self.consumed += 1
            self.in_rows += ids.shape[0]
        if self.null is not None and layer == self.null[0]:
            flat = weights.reshape(-1)
            out = ulp_nudge(flat, self.null[1], self.null_index, null_unit(self.null))
            self.nudged += int((out.view(np.uint32) != flat.view(np.uint32)).sum())
            weights = out.reshape(weights.shape)
            self.null_index += flat.size
        if self.replay is None:
            self.records.append((layer, ids.copy(), weights.copy()))
        return ids, weights

    def finish(self):
        if self.replay is not None and self.consumed != len(self.replay):
            raise RuntimeError(f"replay consumed {self.consumed} of {len(self.replay)} recorded calls")

    def receipt(self, stored):
        """The engine tap's exit line (route_file.hpp receipt): same keys, same meaning; counts are of the stored
        (file-shaped) records, so a chunked file reports the engine's call count."""
        r = {"version": 1}
        rows = sum(int(ids.shape[0]) for _, ids, _ in stored)
        if self.out_path is not None:
            r["out"] = {"path": str(self.out_path), "records": len(stored), "rows": rows}
        if self.in_path is not None:
            done = self.consumed == len(self.replay)
            r["in"] = {"path": str(self.in_path), "records": len(stored), "consumed": len(stored) if done else 0,
                       "rows": rows if done else self.in_rows, "complete": done}
            r["local_flips"] = {"slots": sum(f[0] for f in self.flips.values()),
                                "ids": sum(f[1] for f in self.flips.values()),
                                "rows_changed": sum(f[2] for f in self.flips.values()),
                                "per_layer": [[k, *v[:2]] for k, v in sorted(self.flips.items())]}
        if self.null is not None:
            r["null"] = {"layer": self.null[0], "seed": self.null[1], "nudged": self.nudged,
                         "unit": null_unit(self.null)}
        return "strix-route-file/v1 " + json.dumps(r, separators=(",", ":"))


def write_routes(path, records):
    with open(path, "wb") as f:
        f.write(ROUTE_MAGIC + struct.pack("<II", 1, 0))
        for layer, ids, w in records:
            rows, k = ids.shape
            f.write(struct.pack("<IIII", layer, rows, k, 0))
            f.write(np.ascontiguousarray(ids, "<u4").tobytes() + np.ascontiguousarray(w, "<f4").tobytes())


def read_routes(path):
    from gate_v2 import read_routes as shared
    return [(int(layer), np.array(ids), np.array(w)) for layer, ids, w in shared(path)]


def write_spool_tail(path, ids, positions, rows_logits):
    """strix spool 'selected' rows (records.read_spool with ids + head_rows): row r = position positions[r]."""
    ids = np.asarray(ids, dtype="<u4")
    vocab = rows_logits.shape[1]
    tmp = pathlib.Path(str(path) + ".partial")
    with open(tmp, "wb") as f:
        f.write(SPOOL_SELECTED + struct.pack("<QQQ", vocab, len(positions), ids.size))
        f.write(ids.tobytes() + struct.pack(f"<{len(positions)}Q", *positions))
        for p, z in zip(positions, rows_logits):
            f.write(struct.pack("<IQ", int(ids[p]), p) + np.ascontiguousarray(z, "<f4").tobytes())
        f.write(SPOOL_FOOTER + struct.pack("<Q", len(positions)))
    os.replace(tmp, path)


def tail_positions(n, head_rows):
    if not 2 <= head_rows <= n:
        raise ValueError(f"head rows {head_rows} outside [2, {n}]")
    return list(range(n - head_rows, n - 1))


def tapped(model_cls):
    """The reference model with its router routed through a RouteTap (the experts read the tap's ids and weights)."""
    import torch

    class Tapped(model_cls):
        tap = None

        def on_route(self, pfx, ids, top):
            if self.tap is None:
                return ids, top
            layer = int(pfx.rstrip(".").rsplit(".", 1)[1])
            i, w = self.tap.on_call(layer, ids.numpy().astype(np.uint32), top.numpy().astype(np.float32))
            return torch.from_numpy(i.astype(np.int64)), torch.from_numpy(w)

    return Tapped


def read_manifest(path):
    from gate_v2 import read_manifest as shared
    return shared(path)


def unchunk(records):
    """Engine-shaped records -> one call per layer (rows concatenated in order, layers in first-appearance order)."""
    order, parts = [], {}
    for layer, ids, w in records:
        if layer not in parts:
            order.append(layer)
            parts[layer] = []
        parts[layer].append((ids, w))
    return [(layer, np.concatenate([i for i, _ in parts[layer]]), np.concatenate([w for _, w in parts[layer]]))
            for layer in order]


NULL_ARM = re.compile(r"^(NULLF?)(\d*)$")


def arm_plan(arms, null, ple_arms=()):
    """Reference arm name -> (mode, null or None, reads the pack PLE). Modes: free (records its own routes) or replay
    (replays REF's routes). REF free; NULL / NULLF = --null as given; NULL<s> / NULLF<s> = the same recipe with seed s
    (extra nulls for the 3-null floor; NULL / NULLF stay the historical arms); the --ple-arms pair (replay, free) runs
    the exact reference with the pack's PLE table rows and no null (PLE storage attribution)."""
    plan, ple_arms = {}, tuple(ple_arms or ())
    for arm in arms:
        m = NULL_ARM.match(arm)
        if arm == "REF":
            plan[arm] = ("free", None, False)
        elif arm in ple_arms:
            plan[arm] = ("replay" if arm == ple_arms[0] else "free", None, True)
        elif m:
            seed = int(m.group(2)) if m.group(2) else null[1]
            plan[arm] = ("replay" if m.group(1) == "NULL" else "free", (null[0], seed, *null[2:]), False)
        else:
            raise ValueError(f"reference arm {arm}: REF, NULL[seed], NULLF[seed] or a --ple-arms name")
    if len(plan) != len(arms):
        raise ValueError("reference arms must be distinct")
    return plan


def run_reference(model, manifest, cases, head_rows, out, arms, null, chunk_like=None, ple_arms=(), ple_pack=None):
    out = pathlib.Path(out)
    plan = arm_plan(arms, null, ple_arms)
    if any(p[2] for p in plan.values()) and ple_pack is None:
        raise ValueError("a --ple-arms arm needs --ple-pack")
    exact_ple = getattr(model, "ple_pack", None)
    for d in ("logits", "routes", "positions", "log"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for case in cases:
        ids = [int(t) for t in manifest[case]]
        pos = tail_positions(len(ids), head_rows)
        (out / "positions" / f"{case}.positions").write_text("".join(f"{p}\n" for p in pos), encoding="ascii")
        ref_rte = out / "routes" / f"{case}.REF.rte"
        template = read_routes(out / "routes" / f"{case}.{chunk_like}.rte") if chunk_like else None
        shape = (lambda recs: rechunk(recs, template)) if template is not None else (lambda recs: recs)
        for arm in arms:
            own = out / "routes" / f"{case}.{arm}.rte"
            mode, arm_null, pack_ple = plan[arm]
            if mode == "replay":
                stored = read_routes(ref_rte)
                tap = RouteTap(replay=unchunk(stored), null=arm_null, in_path=ref_rte)
            else:
                tap = RouteTap(null=arm_null, out_path=own)
            model.ple_pack = ple_pack if pack_ple else exact_ple
            model.reset()
            model.tap = tap
            logits = model.forward(ids)
            tap.finish()
            rows = np.asarray(logits[pos[0]:pos[-1] + 1], dtype=np.float32)
            write_spool_tail(out / "logits" / f"{case}.{arm}.bin", ids, pos, rows)
            if tap.out_path is not None:
                stored = shape(tap.records)
                write_routes(own, stored)
            ple_note = f"ple-pack {ple_pack.type} {getattr(ple_pack, 'path', '-')}\n" if pack_ple else ""
            (out / "log" / f"{case}.{arm}.stderr").write_text(
                f"q4_gate reference arm {arm} (tools/qwen4/gate_capture.py)\n{ple_note}{tap.receipt(stored)}\n",
                encoding="utf-8")
            print(f"q4_gate ref {case} {arm}: tokens {len(ids)} rows {len(pos)} calls {len(stored)}"
                  f" nudged {tap.nudged}"
                  + (f" unit {null_unit(tap.null)}" if tap.null is not None else "")
                  + (f" seed {tap.null[1]}" if tap.null is not None and tap.null[1] != null[1] else "")
                  + (f" ple {ple_pack.type}" if pack_ple else ""),
                  flush=True)
        model.tap = None
    model.ple_pack = exact_ple


def rechunk(records, template):
    """REF records (one call per layer) re-split to the template's (layer, rows) sequence, rows consecutive per layer."""
    by_layer, cursor = {}, {}
    for layer, ids, w in records:
        if layer in by_layer:
            raise ValueError(f"REF has layer {layer} twice: already chunked")
        by_layer[layer], cursor[layer] = (ids, w), 0
    out = []
    for layer, tids, _ in template:
        if layer not in by_layer:
            raise ValueError(f"template layer {layer} not in REF")
        ids, w = by_layer[layer]
        a, b = cursor[layer], cursor[layer] + tids.shape[0]
        if b > ids.shape[0] or tids.shape[1] != ids.shape[1]:
            raise ValueError(f"template call layer {layer} rows {a}..{b} k {tids.shape[1]} exceeds REF {ids.shape}")
        out.append((layer, ids[a:b].copy(), w[a:b].copy()))
        cursor[layer] = b
    short = {layer: (cursor[layer], by_layer[layer][0].shape[0]) for layer in by_layer
             if cursor[layer] != by_layer[layer][0].shape[0]}
    if short:
        raise ValueError(f"template does not cover REF rows (layer: used, total): {short}")
    return out


def engine_commands(a, manifest, cases):
    out = pathlib.Path(a.out).resolve()
    lines = []
    if getattr(a, "turbo_candidate", False):
        arms = {"TURBO": ("turbo", True), "TURBOF": ("turbo", False)}
    elif a.native_reference:
        arms = {"REF": ("exact", False), "NULL": ("exact", True), "NULLF": ("exact", False),
                "FAST": ENGINE_ARMS["FAST"], "FASTF": ENGINE_ARMS["FASTF"]}
        layer, seed, unit = parse_null(a.null, default_unit="f32")
        if unit != "f32":
            raise ValueError("the native route nudge requires unit f32")
    else:
        arms = ENGINE_ARMS
    score = "--teacher-forced-score=prompt" if a.prompt_route or a.native_reference else "--teacher-forced-score"
    for case in cases:
        n = int(manifest[case].size)
        context = a.context if a.context is not None else max(n, 4096)
        if context < n:
            raise ValueError(f"{case}: context {context} is shorter than the {n}-token window")
        for arm, (profile, replay) in arms.items():
            env = {"STRIX_MTP": "0"}
            if a.native_reference:
                env.update(STRIX_MOE_ROUTES_IN="", STRIX_MOE_ROUTES_OUT="", STRIX_MOE_ROUTE_NULL="")
                if arm in ("NULL", "NULLF"):
                    env["STRIX_MOE_ROUTE_NULL"] = f"{layer}:{seed}"
            if replay:
                env["STRIX_MOE_ROUTES_IN"] = str(out / "routes" / f"{case}.REF.rte")
            else:
                env["STRIX_MOE_ROUTES_OUT"] = str(out / "routes" / f"{case}.{arm}.rte")
            argv = [a.bin, a.model, "--prompt-ids", str(out / "ids" / f"{case}.ids"), "--context", str(context),
                    "--profile", profile, score, "--generate", "1", "--teacher-logits-file", str(out / "logits" / f"{case}.{arm}.bin"),
                    "--teacher-logits-rows", str(out / "positions" / f"{case}.positions"), *shlex.split(a.extra)]
            lines.append(" ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + " " + shlex.join(argv)
                         + f" 2> {shlex.quote(str(out / 'log' / f'{case}.{arm}.stderr'))}")
    return lines


def check(out, case, arm):
    ref = read_routes(pathlib.Path(out) / "routes" / f"{case}.REF.rte")
    eng = read_routes(pathlib.Path(out) / "routes" / f"{case}.{arm}.rte")
    rl = [(layer, ids.shape) for layer, ids, _ in ref]
    el = [(layer, ids.shape) for layer, ids, _ in eng]
    same = rl == el
    sums = np.concatenate([w.sum(1) for _, _, w in eng]) if eng else np.zeros(0)
    print(f"q4_gate check {case} {arm}: REF calls {len(rl)} engine calls {len(el)} same_structure {int(same)} "
          f"engine weight-sum min {sums.min():.6f} max {sums.max():.6f}")
    if not same:
        print("  capture the reference arms with --chunk-like %s" % arm)
    return 0 if same else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("hf_dir")
    r.add_argument("--manifest", required=True)
    r.add_argument("--head-rows", type=int, default=64)
    r.add_argument("--out", required=True)
    r.add_argument("--arms", default="REF,NULL,NULLF")
    r.add_argument("--null", default="0:1:bf16", help="LAYER[:SEED[:UNIT]], UNIT bf16 (default) or f32")
    r.add_argument("--cases", nargs="*")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--chunk-like", help="engine free arm whose route file gives the router call sequence (e.g. Q4F)")
    r.add_argument("--ple-pack", metavar="GGUF", help="pack (or pack part) whose PLE table the --ple-arms read")
    r.add_argument("--ple-arms", default="", help="REPLAY,FREE: two arm names that read the --ple-pack PLE rows")
    r.add_argument("--pack", metavar="GGUF", help="run the reference on this pack's stored weights (tools/qwen4/"
                   "pack_ref.py: experts, Q8_0 matrices and its PLE table, in every arm; arm names other than REF / NULL* "
                   "need --ple-pack PACK --ple-arms REPLAY,FREE)")
    e = sub.add_parser("engine")
    e.add_argument("--bin", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--manifest", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--cases", nargs="*")
    e.add_argument("--extra", default="")
    e.add_argument("--prompt-route", action="store_true", help="score the shared automatic tiled prompt route")
    reference_mode = e.add_mutually_exclusive_group()
    reference_mode.add_argument("--native-reference", action="store_true",
                                help="generate REF/NULL/NULLF from the same pack and use the tiled scorer")
    reference_mode.add_argument("--turbo-candidate", action="store_true",
                                help="generate TURBO/TURBOF commands against an external REF capture")
    e.add_argument("--null", default="0:1", help="native-reference route nudge LAYER[:SEED] in FP32")
    e.add_argument("--head-rows", type=int, default=64)
    e.add_argument("--context", type=int, help="match the context of the server being qualified")
    k = sub.add_parser("check")
    k.add_argument("out")
    k.add_argument("--case", required=True)
    k.add_argument("--arm", default="Q4F")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return check(a.out, a.case, a.arm)
    manifest = read_manifest(a.manifest)
    cases = a.cases or list(manifest)
    if a.cmd == "engine":
        out = pathlib.Path(a.out)
        for sub_dir in ("ids", "log", "logits", "routes", "positions"):
            (out / sub_dir).mkdir(parents=True, exist_ok=True)
        for case in cases:
            (out / "ids" / f"{case}.ids").write_text(" ".join(str(int(t)) for t in manifest[case]) + "\n",
                                                    encoding="ascii")
            pos = tail_positions(int(manifest[case].size), a.head_rows)
            (out / "positions" / f"{case}.positions").write_text("".join(f"{q}\n" for q in pos), encoding="ascii")
        print("\n".join(engine_commands(a, manifest, cases)))
        return 0
    import torch
    import ref_forward
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.pack:
        import pack_ref
        model = tapped(pack_ref.PackModel)(a.hf_dir, a.pack)
        print(f"q4_gate ref: weights from pack {model.pack_path} ({len(model.w.q8)} Q8_0 release matrices)", flush=True)
    else:
        model = tapped(ref_forward.Model)(a.hf_dir)
    ple_arms = tuple(x for x in a.ple_arms.split(",") if x)
    if ple_arms and (len(ple_arms) != 2 or not a.ple_pack):
        raise SystemExit("--ple-arms takes two names (replay, free) and needs --ple-pack")
    ple_pack = ref_forward.PackPle(a.ple_pack) if a.ple_pack else None
    run_reference(model, manifest, cases, a.head_rows, a.out, a.arms.split(","), parse_null(a.null), a.chunk_like,
                  ple_arms, ple_pack)
    return 0


if __name__ == "__main__":
    sys.exit(main())
