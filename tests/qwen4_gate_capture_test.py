#!/usr/bin/env python3
"""Host test of tools/qwen4/gate_capture.py: the reference arms of a pack-vs-BF16 gate are written in the engine's own
capture formats (spool rows, strix-route-file/v1, route receipts), the null is the engine's one-ulp control bit for bit,
the engine call structure is honoured, and gate_v2 qual scores the arms end to end. A small torch model stands in for
the BF16 reference (same router hook as tools/qwen4/ref_forward.py). Exit 77 = skipped (no numpy / torch)."""
import contextlib
import io
import json
import pathlib
import shlex
import struct
import sys
import tempfile

try:
    import numpy as np
    import torch
except ImportError:
    print("qwen4 gate capture tests: SKIP (numpy/torch missing)")
    sys.exit(77)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/qwen4"), str(ROOT / "tools/strix-gate"), str(ROOT)]
import gate_capture as gc  # noqa: E402
import gate_v2  # noqa: E402
import ref_forward  # noqa: E402
from tools.qualification.option_qual.records import read_spool  # noqa: E402

torch.set_grad_enabled(False)
V, H, L, E, K = 64, 24, 3, 8, 2


class Stub:
    """Toy MoE LM with the reference's router hook: moe() calls self.on_route(pfx, ids, top) after top-k + renorm."""
    on_route = ref_forward.Model.on_route

    def __init__(self, seed=0, weight_noise=0.0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
        self.emb, self.out = r(V, H), r(H, V) * 0.5
        self.gate = [r(H, E) * 0.25 for _ in range(L)]   # small router logits: near ties exist, like a real router
        self.exp = [r(E, H, H) * 0.3 for _ in range(L)]
        if weight_noise:
            n = torch.Generator().manual_seed(seed + 99)
            self.exp = [w + torch.randn(w.shape, generator=n) * weight_noise for w in self.exp]
            self.gate = [w + torch.randn(w.shape, generator=n) * weight_noise for w in self.gate]

    def reset(self):
        pass

    def forward(self, ids):
        x = self.emb[torch.tensor(ids)]
        for i in range(L):
            prob = torch.softmax(x @ self.gate[i], -1)
            top, sel = torch.topk(prob, K, -1)
            top = top / top.sum(-1, keepdim=True)
            sel, top = self.on_route("model.language_model.layers.%d." % i, sel, top)
            y = torch.zeros_like(x)
            for slot in range(K):
                w = self.exp[i][sel[:, slot]]                       # [T, H, H]
                y += top[:, slot:slot + 1] * torch.tanh(torch.einsum("th,thk->tk", x, w))
            x = x + y
        return x @ self.out


def check(cond, what):
    if not cond:
        raise AssertionError(what)


def test_null_formula():
    check(gc.mix64(0) == 0xE220A8397B1DCDAF, "splitmix64 finaliser (first splitmix64 output of seed 0)")
    w = np.array([0.5, 0.25, 0.125, 1.0, 0.0, 3.0e38], np.float32)
    out = gc.ulp_nudge(w, 7, 100)
    for i, (a, b) in enumerate(zip(w.view(np.int32), out.view(np.int32))):
        up = gc.mix64(7 ^ gc.mix64(100 + i)) & 1
        if w[i] == 0.0:
            check(out[i] != 0.0 and abs(float(out[i])) < 1e-44, "zero moves to +-denorm min")
        else:
            check(int(b) - int(a) == (1 if up else -1), f"weight {i}: one ulp in the hashed direction")


def test_null_bf16():
    """bf16 unit: w +- 2^(E-8) for |w| in [2^(E-1), 2^E), same hashed direction as f32; it survives BF16 rounding
    (the f32 ulp does not); parse_null defaults to bf16, f32 stays selectable; the receipt names the unit."""
    w = np.array([0.5, 0.75, 0.125, 1.0, 0.3, 0.0, -0.25], np.float32)
    out = gc.ulp_nudge(w, 7, 100, "bf16")
    f32 = gc.ulp_nudge(w, 7, 100)
    for i in range(w.size):
        up = gc.mix64(7 ^ gc.mix64(100 + i)) & 1
        step = 2.0 ** -133 if w[i] == 0 else 2.0 ** (np.frexp(np.float32(abs(w[i])))[1] - 8)
        check(float(out[i]) - float(w[i]) == (step if up else -step), f"weight {i}: one bf16 ulp, hashed direction")
        check((out[i] > w[i]) == (f32[i] > w[i]), f"weight {i}: same direction as the engine's f32 nudge")

    def bf16(x):  # round to nearest even BF16, back to FP32
        u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
        return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)
    exact = w[:4]   # BF16-representable
    check(np.array_equal(bf16(gc.ulp_nudge(exact, 7, 100)), exact), "an f32 ulp vanishes under BF16 rounding")
    check(not np.any(bf16(gc.ulp_nudge(exact, 7, 100, "bf16")) == exact), "a bf16 ulp survives BF16 rounding")
    check(gc.parse_null("0:1") == (0, 1, "bf16") and gc.parse_null("3") == (3, 0, "bf16"), "default unit bf16")
    check(gc.parse_null("0:1:f32") == (0, 1, "f32"), "f32 unit selectable")
    for bad in ("0:1:fp8", "x", "0:1:bf16:2", "0:-1"):
        try:
            gc.parse_null(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_null accepted {bad!r}")
    tap = gc.RouteTap(null=(0, 1, "bf16"))
    tap.on_call(0, np.array([[0, 1]], np.uint32), np.array([[0.75, 0.25]], np.float32))
    r = json.loads(tap.receipt(tap.records).split(" ", 1)[1])
    check(r["null"] == {"layer": 0, "seed": 1, "nudged": 2, "unit": "bf16"}, f"receipt names the unit: {r['null']}")
    check(gc.RouteTap(null=(0, 1)).null == (0, 1) and gc.null_unit((0, 1)) == "f32", "a 2-tuple null is the f32 one")


def make_manifest(d, cases=13, tokens=72):
    g = np.random.default_rng(5)
    lines = []
    for c in range(cases):
        ids = g.integers(0, V, tokens)
        (d / f"w{c:02d}.ids").write_text(" ".join(map(str, ids)) + "\n", encoding="ascii")
        lines.append(f"w{c:02d} {tokens} w{c:02d}.ids")
    (d / "windows.tsv").write_text("\n".join(lines) + "\n", encoding="ascii")
    return gate_v2.read_manifest(d / "windows.tsv")


def engine_arm(model_seed_noise, out, man, case, arm, replay, head_rows, chunks=1):
    """A stand-in engine arm through the same tap (as the C++ tap would), optional split into `chunks` calls/layer."""
    m = gc.tapped(Stub)(0, model_seed_noise)
    ids = [int(t) for t in man[case]]
    pos = gc.tail_positions(len(ids), head_rows)
    ref = out / "routes" / f"{case}.REF.rte"
    own = out / "routes" / f"{case}.{arm}.rte"
    tap = gc.RouteTap(replay=gc.unchunk(gc.read_routes(ref)), in_path=ref) if replay else gc.RouteTap(out_path=own)
    m.tap = tap
    z = m.forward(ids)
    tap.finish()
    gc.write_spool_tail(out / "logits" / f"{case}.{arm}.bin", ids, pos, np.asarray(z[pos[0]:pos[-1] + 1], np.float32))
    stored = gc.read_routes(ref) if replay else tap.records
    if not replay and chunks > 1:   # engine order: chunk-major, every layer per chunk
        n = len(ids)
        cut = [n * c // chunks for c in range(chunks + 1)]
        stored = [(layer, i[cut[c]:cut[c + 1]], w[cut[c]:cut[c + 1]]) for c in range(chunks) for layer, i, w in stored]
    if not replay:
        gc.write_routes(own, stored)
    (out / "log" / f"{case}.{arm}.stderr").write_text(tap.receipt(stored) + "\n", encoding="utf-8")


def test_end_to_end(chunks, noise=0.02):
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        man = make_manifest(d)
        out = d / "out"
        for sub in ("logits", "routes", "log"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        head_rows = 64
        cases = list(man)
        if chunks > 1:
            for case in cases:
                engine_arm(noise, out, man, case, "Q4F", False, head_rows, chunks)
        with contextlib.redirect_stdout(io.StringIO()):
            gc.run_reference(gc.tapped(Stub)(0), man, cases, head_rows, out, ["REF", "NULL", "NULLF"],
                             gc.parse_null("0:1"),
                             "Q4F" if chunks > 1 else None)
        case = cases[0]
        rows = list(read_spool(out / "logits" / f"{case}.REF.bin", ids=man[case], head_rows=head_rows))
        check(len(rows) == head_rows - 1 and rows[0].position == len(man[case]) - head_rows, "spool tail rows")
        ref = gate_v2.read_routes(out / "routes" / f"{case}.REF.rte")
        check(len(ref) == L * chunks and all(ids.shape[1] == K for _, ids, _ in ref), "router call sequence")
        if chunks > 1:
            q4f = gate_v2.read_routes(out / "routes" / f"{case}.Q4F.rte")
            check([(a, i.shape) for a, i, _ in ref] == [(a, i.shape) for a, i, _ in q4f], "REF takes the engine's calls")
        null = np.fromfile(out / "logits" / f"{case}.NULL.bin", np.uint8)
        check(not np.array_equal(null, np.fromfile(out / "logits" / f"{case}.REF.bin", np.uint8)), "null moves bits")
        receipt = gate_v2.route_receipt((out / "log" / f"{case}.NULL.stderr").read_bytes(), "NULL")
        check(receipt["in"]["complete"] and receipt["null"]["nudged"] > 0, "NULL replays REF and applies the nudge")
        for case in cases:
            if chunks == 1:
                engine_arm(noise, out, man, case, "Q4F", False, head_rows)
            engine_arm(noise, out, man, case, "Q4", True, head_rows)
        argv = ["qual", str(out), "--format", "spool-tail", "--manifest", str(d / "windows.tsv"), "--head-rows",
                str(head_rows), "--ref", "REF", "--cand", "Q4", "--null", "NULL", "--cand-free", "Q4F",
                "--null-free", "NULLF", "--json", str(d / "gate.json")]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = gate_v2.main(argv)
        text = buf.getvalue()
        check(rc in (0, 1, 3, 4), f"gate gave a verdict (rc {rc}):\n{text[-1500:]}")
        check("flip" in text.lower(), "R1 route flips scored")
        return rc


def test_three_nulls():
    """NULL<s> / NULLF<s> arms (seeds 2, 3) next to the seed-1 arms; the gate takes three replay and three free nulls,
    averages them per window, pools their free flips; the seed-1 arms are unchanged by the extra arms."""
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        man = make_manifest(d)
        out, one = d / "out", d / "one"
        cases, head_rows = list(man), 64
        arms = ["REF", "NULL", "NULLF", "NULL2", "NULLF2", "NULL3", "NULLF3"]
        with contextlib.redirect_stdout(io.StringIO()):
            gc.run_reference(gc.tapped(Stub)(0), man, cases, head_rows, out, arms, gc.parse_null("0:1"))
            gc.run_reference(gc.tapped(Stub)(0), man, cases, head_rows, one, ["REF", "NULL", "NULLF"], gc.parse_null("0:1"))
        for arm in ("REF", "NULL", "NULLF"):
            check((out / "logits" / f"{cases[0]}.{arm}.bin").read_bytes() == (one / "logits" / f"{cases[0]}.{arm}.bin").read_bytes(),
                  f"{arm} unchanged by the extra null arms")
        n1, n2 = ((out / "logits" / f"{cases[0]}.{x}.bin").read_bytes() for x in ("NULL", "NULL2"))
        check(n1 != n2, "seed 2 is another null")
        r2 = gate_v2.route_receipt((out / "log" / f"{cases[0]}.NULLF2.stderr").read_bytes(), "NULLF2")
        check(r2["null"]["seed"] == 2 and r2["null"]["unit"] == "bf16" and "in" not in r2, "NULLF2 = free, seed 2")
        r3 = gate_v2.route_receipt((out / "log" / f"{cases[0]}.NULL3.stderr").read_bytes(), "NULL3")
        check(r3["null"]["seed"] == 3 and r3["in"]["complete"], "NULL3 = replay of REF, seed 3")
        for case in cases:
            engine_arm(0.02, out, man, case, "Q4F", False, head_rows)
            engine_arm(0.02, out, man, case, "Q4", True, head_rows)
        base = ["qual", str(out), "--format", "spool-tail", "--manifest", str(d / "windows.tsv"), "--head-rows",
                str(head_rows), "--ref", "REF", "--cand", "Q4", "--cand-free", "Q4F"]
        res = {}
        for tag, nulls in (("1", ["1"]), ("3", ["1", "2", "3"])):
            argv = list(base)
            for s in nulls:
                argv += ["--null", "NULL" + ("" if s == "1" else s), "--null-free", "NULLF" + ("" if s == "1" else s)]
            argv += ["--json", str(d / f"g{tag}.json")]
            with contextlib.redirect_stdout(io.StringIO()):
                rc = gate_v2.main(argv)
            check(rc in (0, 1, 3, 4), f"gate with {tag} null(s) gave a verdict (rc {rc})")
            res[tag] = json.loads((d / f"g{tag}.json").read_text())
        check("null_free_all" not in res["1"] and res["3"]["null_free_all"] == ["NULLF", "NULLF2", "NULLF3"],
              "JSON lists the free nulls only when there are several")
        # the 3-null free window null KL is the mean of the three one-null KLs
        singles = []
        for s in ("NULLF", "NULLF2", "NULLF3"):
            argv = base + ["--null", "NULL", "--null-free", s, "--json", str(d / f"s{s}.json")]
            with contextlib.redirect_stdout(io.StringIO()):
                gate_v2.main(argv)
            singles.append(json.loads((d / f"s{s}.json").read_text()))
        w3 = {w["case"] if "case" in w else w["name"]: w for w in res["3"]["windows"]}
        name = next(iter(w3))
        ones = [{w.get("case", w.get("name")): w for w in x["windows"]}[name]["free_run"]["null_kl"] for x in singles]
        check(abs(w3[name]["free_run"]["null_kl"] - float(np.mean(sorted(ones)))) < 1e-12, "free null KL = mean of nulls")
        fl = [{w.get("case", w.get("name")): w for w in x["windows"]}[name]["flips"]["null"] for x in singles]
        merged = w3[name]["flips"]["null"]
        check(merged["ids"] == sum(f["ids"] for f in fl) and merged["slots"] == sum(f["slots"] for f in fl),
              "free null flips pooled over the three nulls")


def test_ple_arms():
    """--ple-arms (replay, free) run the reference with the pack PLE (model.ple_pack set only for those arms)."""
    class Pack:
        type, path = "iq4_nl", "pack.gguf"

    class PleStub(Stub):
        ple_pack = None

        def forward(self, ids):
            seen.append(self.ple_pack)
            y = Stub.forward(self, ids)
            return y + 0.05 * torch.cos(y) if self.ple_pack is not None else y

    seen = []
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        man = make_manifest(d, cases=2)
        out, cases = d / "out", list(make_manifest(d, cases=2))
        model = gc.tapped(PleStub)(0)
        pack = Pack()
        with contextlib.redirect_stdout(io.StringIO()):
            gc.run_reference(model, man, cases, 64, out, ["REF", "P4", "P4F"], gc.parse_null("0:1"), None,
                             ("P4", "P4F"), pack)
        check(seen[:3] == [None, pack, pack] and model.ple_pack is None, "pack PLE only for the PLE arms, restored")
        rp = gate_v2.route_receipt((out / "log" / f"{cases[0]}.P4.stderr").read_bytes(), "P4")
        rf = gate_v2.route_receipt((out / "log" / f"{cases[0]}.P4F.stderr").read_bytes(), "P4F")
        check(rp["in"]["complete"] and "null" not in rp and "out" in rf and "null" not in rf and "in" not in rf,
              "P4 replays REF routes, P4F runs free, neither carries a null")
        check("ple-pack iq4_nl pack.gguf" in (out / "log" / f"{cases[0]}.P4.stderr").read_text(), "PLE receipt line")
        check((out / "logits" / f"{cases[0]}.P4.bin").read_bytes() != (out / "logits" / f"{cases[0]}.REF.bin").read_bytes(),
              "PLE arm moves the logits")
        for bad in (["REF", "X"], ["REF", "NULL", "NULL"]):
            try:
                gc.arm_plan(bad, gc.parse_null("0:1"))
            except ValueError:
                continue
            raise AssertionError(f"arm list {bad} must be refused")
        try:
            gc.run_reference(model, man, cases, 64, out, ["REF", "P4"], gc.parse_null("0:1"), None, ("P4", "P4F"), None)
        except ValueError:
            pass
        else:
            raise AssertionError("PLE arms without a pack must be refused")


def test_engine_prompt_commands():
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        make_manifest(d, cases=1)
        base = ["engine", "--bin", "decoder", "--model", "pack.gguf", "--manifest", str(d / "windows.tsv"),
                "--out", str(d / "out"), "--head-rows", "32", "--context", "8192"]
        for extra in ([], ["--prompt-route"], ["--native-reference", "--null", "2:7"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                check(gc.main(base + extra) == 0, "engine commands generated")
            commands = [shlex.split(line) for line in out.getvalue().splitlines()]
            mode = "--teacher-forced-score=prompt" if extra else "--teacher-forced-score"
            check(all(mode in cmd and cmd[cmd.index("--context") + 1] == "8192" for cmd in commands),
                  "engine commands keep the explicit capture mode and server context")
            if "--native-reference" in extra:
                check([cmd[cmd.index("--profile") + 1] for cmd in commands] == ["exact"] * 3 + ["fast"] * 2,
                      "native reference arms precede FAST replay and free controls")
                check([cmd[3] for cmd in commands] ==
                      ["STRIX_MOE_ROUTE_NULL=", "STRIX_MOE_ROUTE_NULL=2:7", "STRIX_MOE_ROUTE_NULL=2:7",
                       "STRIX_MOE_ROUTE_NULL=", "STRIX_MOE_ROUTE_NULL="],
                      "only the two native null arms nudge routes")
                ref = str(d / "out/routes/w00.REF.rte")
                check(commands[0][2] == "STRIX_MOE_ROUTES_OUT=" + ref and
                      all(commands[i][1] == "STRIX_MOE_ROUTES_IN=" + ref for i in (1, 3)),
                      "null replay and candidate replay use the native reference recording")

        turbo = io.StringIO()
        with contextlib.redirect_stdout(turbo):
            check(gc.main(base + ["--turbo-candidate", "--prompt-route"]) == 0, "TURBO commands generated")
        replay, free = [shlex.split(line) for line in turbo.getvalue().splitlines()]
        check(all(cmd[cmd.index("--profile") + 1] == "turbo" and "--teacher-forced-score=prompt" in cmd
                  for cmd in (replay, free)), "TURBO arms explicitly select the tiled TURBO capture")
        check(replay[1].endswith(".REF.rte") and free[1].endswith(".TURBOF.rte"),
              "TURBO replay binds the reference and the free arm records its routes")


def main():
    test_engine_prompt_commands()
    test_null_formula()
    test_null_bf16()
    test_three_nulls()
    test_ple_arms()
    rc0 = test_end_to_end(1, noise=0.0)
    check(rc0 == 0, f"a candidate equal to the reference passes (rc {rc0})")
    rc1 = test_end_to_end(1)
    rc3 = test_end_to_end(3)
    check(rc1 == 1 and rc3 == 1, f"perturbed experts and router fail (rc {rc1}, {rc3})")
    print(f"qwen4 gate capture tests: PASS (equal arm rc {rc0}; perturbed one-call {rc1}, chunked {rc3})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
