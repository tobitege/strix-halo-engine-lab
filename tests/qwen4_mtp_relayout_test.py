#!/usr/bin/env python3
"""Host test of tools/qwen4/mtp_relayout.py on synthetic GGUF files (no model needed).

Invariant: the output has the TEMPLATE census (names, order, types, dims) and metadata (bar general.source), and every
tensor's bytes are exactly the PUBLISHED bytes it maps to (a fused down_inject splits by whole rows: down rows first,
then inject rows); anything that would need a value change (norm re-base) or has no place in the census is refused.
The published embedding/head copies are dropped only as the target's own tensors: byte-identical (same type) or equal in
value (dequantised; the Q6_K / IQ4_NL / Q4_0 / Q8_0 decoders are checked against a scalar transcription of the ggml
reference loops), otherwise refused; without a target only by the explicit unverified switch."""
import os, struct, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools", "qwen4"))
import mtp_relayout as R  # noqa: E402
from gguf_join import Header, Refused  # noqa: E402
from qwen4_join_test import kv_str, kv_u32, rnd, s, write_part  # noqa: E402

W = 64  # row width: two Q8_0 blocks (68 bytes per row)
RB = W // 32 * 34


def kv_bool(k, v):
    return s(k) + struct.pack("<IB", 7, 1 if v else 0)


def f32(vals):
    return struct.pack("<%df" % len(vals), *vals)


def norm(mean):
    return f32([mean + 0.01 * i for i in range(W)])


def files(d, shift=0.0, extra=None, shared=True, down_rows=6, bad_dims=False):
    tpl, pub = os.path.join(d, "tpl.gguf"), os.path.join(d, "pub.gguf")
    meta = [kv_str("general.architecture", "qwen4exp"), kv_str("general.source", "convert.py"),
            kv_u32("qwen4exp.block_count", 2)] + ([kv_bool("qwen4exp.nextn_shared_target_tensors", True)] if shared else [])
    write_part(tpl, meta, [
        ("blk.2.attn_q.weight", 8, [W, 3], rnd(3 * RB, "old-q")),
        ("blk.2.hc_attn_down.weight", 8, [W, 6], rnd(6 * RB, "old-d")),
        ("blk.2.hc_attn_inject.weight", 8, [W, 2], rnd(2 * RB, "old-i")),
        ("blk.2.hc_attn_norm.weight", 0, [W], norm(1.5)),
        ("blk.2.nextn.enorm.weight", 0, [W], norm(0.2)),
    ])
    pub_tensors = [
        ("output.weight", 8, [W, 4], rnd(4 * RB, "out")),
        ("token_embd.weight", 8, [W, 4], rnd(4 * RB, "emb")),
        ("blk.2.attn_q.weight", 8, [W, 4 if bad_dims else 3], rnd((4 if bad_dims else 3) * RB, "new-q")),
        ("blk.2.hc_attn_down_inject.weight", 8, [W, down_rows + 2], rnd((down_rows + 2) * RB, "new-di")),
        ("blk.2.hc_attn_norm.weight", 0, [W], norm(1.45 + shift)),
        ("blk.2.nextn.enorm.weight", 0, [W], norm(0.21 + shift)),
    ] + (extra or [])
    write_part(pub, [kv_str("general.architecture", "qwen4exp"), kv_str("general.quantized_by", "x")], pub_tensors)
    return tpl, pub, {t[0]: t[3] for t in pub_tensors}


def target(d, src, out_bytes=None, emb_bytes=None, out_type=8, emb_type=8, out_dims=None):
    path = os.path.join(d, "target.gguf")
    write_part(path, [kv_str("general.architecture", "qwen4exp")], [
        ("token_embd.weight", emb_type, [W, 4], emb_bytes if emb_bytes is not None else src["token_embd.weight"]),
        ("output.weight", out_type, out_dims or [W, 4], out_bytes if out_bytes is not None else src["output.weight"]),
    ])
    return path


def f16(x):
    return struct.pack("<e", x)


def q8_block(seed, scale=0.01):
    q = rnd(32, seed)
    return f16(scale) + q


def ref_q8(block):
    d = struct.unpack("<e", block[:2])[0]
    return [d * struct.unpack("<b", block[2 + j:3 + j])[0] for j in range(32)]


def ref_q4_0(block):
    d, qs = struct.unpack("<e", block[:2])[0], block[2:]
    return [((qs[j] & 15) - 8) * d for j in range(16)] + [((qs[j] >> 4) - 8) * d for j in range(16)]


def ref_iq4_nl(block):
    d, qs = struct.unpack("<e", block[:2])[0], block[2:]
    v = R.IQ4_NL_VALUES
    return [d * v[qs[j] & 15] for j in range(16)] + [d * v[qs[j] >> 4] for j in range(16)]


def ref_q6_k(block):
    # Scalar transcription of ggml dequantize_row_q6_K for one 256-value block.
    ql, qh, sc, d = block[:128], block[128:192], struct.unpack("<16b", block[192:208]), struct.unpack("<e", block[208:210])[0]
    y = [0.0] * 256
    for n in range(2):
        for l in range(32):
            i = l // 16
            q1 = ((ql[64 * n + l] & 15) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[64 * n + l + 32] & 15) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32
            s0 = 8 * n + i
            y[128 * n + l] = d * sc[s0] * q1
            y[128 * n + l + 32] = d * sc[s0 + 2] * q2
            y[128 * n + l + 64] = d * sc[s0 + 4] * q3
            y[128 * n + l + 96] = d * sc[s0 + 6] * q4
    return y


def check_decoders(np):
    cases = [(8, q8_block("q8a") + q8_block("q8b", 0.5), ref_q8, 34),
             (2, f16(0.25) + rnd(16, "q4a") + f16(-0.125) + rnd(16, "q4b"), ref_q4_0, 18),
             (20, f16(0.03) + rnd(16, "iqa") + f16(0.7) + rnd(16, "iqb"), ref_iq4_nl, 18),
             (14, rnd(192, "q6a") + bytes((x % 64) for x in rnd(16, "q6s")) + f16(0.002), ref_q6_k, 210)]
    for t, raw, ref, bb in cases:
        want = [v for k in range(len(raw) // bb) for v in ref(raw[k * bb:(k + 1) * bb])]
        got = R.dequantize_rows(np, raw, t, len(want)).ravel().tolist()
        assert len(got) == len(want) and all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(got, want)), t


def tensor_bytes(path, h, name):
    t = next(x for x in h.tensors if x["name"] == name)
    with open(path, "rb") as f:
        f.seek(h.data_start + t["offset"])
        return f.read(t["nbytes"])


def Header_tensors(path, src):
    """(name, type, dims, bytes) of every tensor of a synthetic file written by files()."""
    h = Header(path)
    return [(t["name"], t["type"], t["dims"], tensor_bytes(path, h, t["name"])) for t in h.tensors]


def refused(fn):
    try:
        fn()
    except Refused as e:
        return str(e)
    raise AssertionError("expected a refusal")


def main():
    with tempfile.TemporaryDirectory() as d:
        tpl, pub, src = files(d)
        out = os.path.join(d, "out.gguf")
        summary = R.write(pub, tpl, out, os.path.join(d, "r.json"), target=target(d, src))
        o, t = Header(out), Header(tpl)
        assert [(x["name"], x["type"], x["dims"]) for x in o.tensors] == [(x["name"], x["type"], x["dims"]) for x in t.tensors]
        assert [k for k, *_ in o.kv] == [k for k, *_ in t.kv], "metadata keys and order are the template's"
        for (k, _, raw, v), (k2, _, raw2, _) in zip(o.kv, t.kv):
            assert (raw == raw2) == (k != "general.source"), k
        assert "mtp_relayout.py" in o.meta("general.source")
        di = src["blk.2.hc_attn_down_inject.weight"]
        assert tensor_bytes(out, o, "blk.2.hc_attn_down.weight") == di[:6 * RB], "down = the first rows"
        assert tensor_bytes(out, o, "blk.2.hc_attn_inject.weight") == di[6 * RB:], "inject = the rows after down"
        for name in ("blk.2.attn_q.weight", "blk.2.hc_attn_norm.weight", "blk.2.nextn.enorm.weight"):
            assert tensor_bytes(out, o, name) == src[name], name
        assert summary["dropped_shared_target_tensors"] == ["output.weight", "token_embd.weight"]
        check = summary["shared_target_check"]
        assert [(r["name"], r["verdict"]) for r in check["tensors"]] == [("output.weight", "bytes-equal"),
                                                                         ("token_embd.weight", "bytes-equal")], check
    with tempfile.TemporaryDirectory() as d:  # dropping the shared copies needs the target check or the explicit switch
        tpl, pub, src = files(d)
        assert "--target" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
        summary = R.write(pub, tpl, os.path.join(d, "o.gguf"), unverified_shared=True)
        assert summary["shared_target_check"] == "unverified"
        assert R.main([pub, tpl, os.path.join(d, "o2.gguf"), "--target", target(d, src), "--unverified-shared"]) == 2
    with tempfile.TemporaryDirectory() as d:  # other dims in the target: refused before any value is read
        tpl, pub, src = files(d)
        tgt = target(d, src, out_bytes=rnd(5 * RB, "out"), out_dims=[W, 5])
        assert "dims" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf"), target=tgt))
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is None:
        with tempfile.TemporaryDirectory() as d:
            tpl, pub, src = files(d)
            tgt = target(d, src, out_bytes=rnd(4 * RB, "another head"))
            assert "numpy" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf"), target=tgt))
        print("qwen4_mtp_relayout_test: value checks SKIPPED (no numpy)")
    else:
        check_decoders(np)
        with tempfile.TemporaryDirectory() as d:  # same type, other values (a retrained head): refused
            good = b"".join(q8_block("pub-%d" % i) for i in range(8))
            tpl, pub, src = files(d)
            write_part(pub, [kv_str("general.architecture", "qwen4exp")],
                       [("output.weight", 8, [W, 4], good), ("token_embd.weight", 8, [W, 4], good)] +
                       [(n, *rest) for n, *rest in Header_tensors(pub, src) if n not in ("output.weight", "token_embd.weight")])
            other = b"".join(q8_block("tgt-%d" % i) for i in range(8))
            tgt = target(d, src, out_bytes=other, emb_bytes=good)
            assert "not the target's tensor" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf"), target=tgt))
            # Across types, the same values agree: the target holds the F32 values of the published Q8_0 rows.
            f32_rows = f32([v for k in range(8) for v in ref_q8(good[34 * k:34 * (k + 1)])])
            tgt = target(d, src, out_bytes=f32_rows, emb_bytes=good, out_type=0)
            summary = R.write(pub, tpl, os.path.join(d, "o.gguf"), target=tgt)
            recs = {r["name"]: r for r in summary["shared_target_check"]["tensors"]}
            assert recs["token_embd.weight"]["verdict"] == "bytes-equal"
            assert recs["output.weight"]["verdict"] == "values-agree" and recs["output.weight"]["rel_rms"] < 1e-6, recs
            # The check alone (--verify-shared) on the same pair.
            assert R.main(["--verify-shared", pub, tgt]) == 0
            assert R.main(["--verify-shared", pub, target(d, src, out_bytes=other, emb_bytes=good)]) == 2
    with tempfile.TemporaryDirectory() as d:  # a +1 norm re-base is a value change: refused
        tpl, pub, _ = files(d, shift=1.0)
        assert "norm convention" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    with tempfile.TemporaryDirectory() as d:  # unknown published tensor: no place in the census
        tpl, pub, _ = files(d, extra=[("blk.2.mystery.weight", 0, [W], norm(0.0))])
        assert "no place" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    with tempfile.TemporaryDirectory() as d:  # the head copies are dropped only when the template borrows the target's
        tpl, pub, _ = files(d, shared=False)
        msg = refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
        assert "output.weight" in msg or "token_embd.weight" in msg, msg
    with tempfile.TemporaryDirectory() as d:  # fused row count must equal down + inject
        tpl, pub, _ = files(d, down_rows=5)
        assert "rows" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    with tempfile.TemporaryDirectory() as d:  # same name, other dims
        tpl, pub, _ = files(d, bad_dims=True)
        assert "differ" in refused(lambda: R.write(pub, tpl, os.path.join(d, "o.gguf")))
    print("qwen4_mtp_relayout_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
