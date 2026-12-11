#!/usr/bin/env python3
"""Host test of tools/qwen4/gguf_join.py on synthetic split GGUF files (no model needed)."""
import hashlib, os, struct, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "qwen4"))
import gguf_join as J  # noqa: E402


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv_u32(k, v):
    return s(k) + struct.pack("<II", 4, v)


def kv_u16(k, v):
    return s(k) + struct.pack("<IH", 2, v)


def kv_str(k, v):
    return s(k) + struct.pack("<I", 8) + s(v)


def kv_arr_i32(k, vals):
    return s(k) + struct.pack("<IIQ", 9, 5, len(vals)) + struct.pack("<%di" % len(vals), *vals)


def write_part(path, kvs, tensors, align=32):
    """tensors: (name, type, dims, data bytes)"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    off, blobs = 0, []
    for name, t, dims, data in tensors:
        off += (align - off % align) % align
        head += s(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off)
        blobs.append((off, data))
        off += len(data)
    head += b"\0" * ((align - len(head) % align) % align)
    with open(path, "wb") as f:
        f.write(head)
        for o, data in blobs:
            f.write(b"\0" * (len(head) + o - f.tell()))
            f.write(data)


def rnd(n, seed):
    out, h = b"", hashlib.sha256(seed.encode()).digest()
    while len(out) < n:
        out += h
        h = hashlib.sha256(h).digest()
    return out[:n]


def make(d, n_parts=2, bad=None):
    base = os.path.join(d, "m")
    common = [kv_str("general.architecture", "qwen4exp"), kv_u32("qwen4exp.block_count", 2),
              kv_arr_i32("qwen4exp.rope.dimension_sections", [11, 11, 10, 0])]
    t1 = [("blk.0.attn_qkv_gate.weight", 8, [64, 6], rnd(2 * 34 * 6, "a")),  # Q8_0, 6 rows
          ("blk.0.ssm_a", 0, [3], rnd(12, "b"))]
    t2 = [("blk.1.ffn_down_exps.weight", 14, [256, 2, 2], rnd(210 * 4, "c")),  # Q6_K
          ("output.weight", 12, [256, 3], rnd(144 * 3, "d")),  # Q4_K
          ("blk.1.ssm_out.weight", 202, [64, 5], rnd(2 * 34 * 5, "f"))]  # planes4 with a one-row tail
    groups = [t1, t2] if n_parts == 2 else [t1 + t2]
    total = sum(len(g) for g in groups)
    paths = []
    for i, g in enumerate(groups):
        kvs = (common if i == 0 else []) + [kv_u16("split.no", i), kv_u16("split.count", len(groups)),
                                            kv_u32("split.tensors.count", total + (1 if bad == "count" else 0))]
        if bad == "foreign" and i == 1:
            kvs.append(kv_u32("qwen4exp.block_count", 3))
        if bad == "dup" and i == 1:
            g = g + [("blk.0.ssm_a", 0, [3], rnd(12, "e"))]
        if bad == "planes4-rank" and i == 1:
            name, tensor_type, dims, data = g[-1]
            g = g[:-1] + [(name, tensor_type, dims + [1], data)]
        p = "%s-%05d-of-%05d.gguf" % (base, i + 1, len(groups))
        write_part(p, kvs, g)
        paths.append(p)
    return paths, groups


def main():
    fails = 0

    def check(ok, what):
        nonlocal fails
        if not ok:
            print("FAIL:", what)
            fails += 1

    with tempfile.TemporaryDirectory() as d:
        paths, groups = make(d)
        out = os.path.join(d, "joined.gguf")
        summary = J.write(paths[0], out, os.path.join(d, "r.json"))
        h = J.Header(out)
        check([t["name"] for t in h.tensors] == [t[0] for g in groups for t in g], "tensor order part 1 then part 2")
        check(h.meta("split.count") is None and h.meta("split.no") is None, "split.* keys dropped")
        check(h.meta("general.architecture") == "qwen4exp" and h.meta("qwen4exp.block_count") == 2, "metadata kept")
        check(len(h.kv) == 3, "kv count = part-1 keys minus split.*")
        with open(out, "rb") as f:
            for t, src in zip(h.tensors, [t for g in groups for t in g]):
                f.seek(h.data_start + t["offset"])
                check(f.read(t["nbytes"]) == src[3] and t["type"] == src[1] and t["dims"] == src[2],
                      "bytes/type/dims identical: " + t["name"])
                check(t["offset"] % 32 == 0, "aligned: " + t["name"])
        check(summary["read_back"].startswith("every tensor"), "read-back receipt")
        check(os.path.getsize(out) == summary["out_bytes"], "size as planned")
        # metadata entries copied byte for byte (array entry included)
        h1 = J.Header(paths[0])
        check([raw for k, _, raw, _ in h.kv] == [raw for k, _, raw, _ in h1.kv if not k.startswith("split.")],
              "metadata bytes identical")

    for bad, needle in (("count", "split.tensors.count"), ("foreign", "is not part 1's"), ("dup", "repeated"),
                        ("planes4-rank", "2-D planes4 dimensions")):
        with tempfile.TemporaryDirectory() as d:
            paths, _ = make(d, bad=bad)
            try:
                J.write(paths[0], os.path.join(d, "o.gguf"))
                check(False, "refusal expected: " + bad)
            except J.Refused as e:
                check(needle in str(e), "refusal %s: %s" % (bad, e))
    with tempfile.TemporaryDirectory() as d:
        paths, _ = make(d)
        os.remove(paths[1])
        try:
            J.write(paths[0], os.path.join(d, "o.gguf"))
            check(False, "missing part refused")
        except J.Refused as e:
            check("missing part" in str(e), "missing part message")
        try:
            J.write(os.path.join(d, "plain.gguf"), os.path.join(d, "o.gguf"))
            check(False, "non-split name refused")
        except J.Refused as e:
            check("first part" in str(e), "non-split name message")

    print("qwen4 join tests: " + ("PASS" if fails == 0 else "FAIL (%d)" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
