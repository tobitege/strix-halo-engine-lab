#!/usr/bin/env python3
"""Join the parts of a split GGUF ("...-00001-of-0000N.gguf") into one file, losslessly.

The HIP Qwen loader maps one file (one model mapping, one residency base, one PLE file read). A published model
released in N parts is joined here by byte copy, nothing else:
  - metadata: every key/value entry of part 1 copied byte for byte, except the `split.*` keys (count fixed);
    the other parts may only carry `split.*` keys plus keys equal to part 1's (else refused);
  - tensors: the tensor infos of part 1, then part 2, ... in file order, names unique; each tensor's data bytes are
    copied unchanged (same ggml type, same dimensions, no dequantise/requantise), offsets re-laid at the alignment;
  - fused-row tensors (e.g. `attn_qkv_gate`) stay fused: the engine splits them at load (strix/qwen_fused_rows.hpp).
The receipt (JSON) lists every tensor with its source part and the sha256 of its bytes, read back from the output.

  python tools/qwen4/gguf_join.py PART1.gguf OUT.gguf [--receipt OUT.json] [--plan-only]
PART1 must be the "-00001-of-" part; the others are found next to it.
"""
import argparse, hashlib, json, os, re, struct, sys

ALIGN_KEY = "general.alignment"
# ggml type -> (block elements, block bytes)
GEOMETRY = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
            11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74),
            18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1),
            25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 201: (32, 18), 202: (32, 34)}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Refused(Exception):
    pass


def parts_of(first):
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", first)
    if not m:
        raise Refused("not the first part of a split GGUF (…-00001-of-NNNNN.gguf): " + first)
    n = int(m.group(2))
    paths = ["%s-%05d-of-%05d.gguf" % (m.group(1), i, n) for i in range(1, n + 1)]
    for p in paths:
        if not os.path.isfile(p):
            raise Refused("missing part: " + p)
    return paths


class Header:
    """Raw GGUF v3 header: key/value entries kept as their exact bytes, tensor infos parsed."""

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        with open(path, "rb") as f:
            buf = f.read(min(self.size, 64 << 20))
        self.buf, self.pos = buf, 0
        if self._take(4) != b"GGUF":
            raise Refused("not a GGUF file: " + path)
        (self.version,) = self._u("<I")
        if self.version != 3:
            raise Refused("not a GGUF v3 file: " + path)
        n_tensors, n_kv = self._u("<QQ")
        self.kv = []  # (key, value type, raw bytes of the whole entry, decoded scalar or None)
        for _ in range(n_kv):
            start = self.pos
            key = self._str()
            (vt,) = self._u("<I")
            value = self._value(vt)
            self.kv.append((key, vt, buf[start:self.pos], value))
        self.tensors = []
        for _ in range(n_tensors):
            name = self._str()
            (nd,) = self._u("<I")
            dims = list(self._u("<%dQ" % nd))
            gtype, off = self._u("<IQ")
            if gtype not in GEOMETRY:
                raise Refused("%s: tensor %s has ggml type %d with no pinned geometry" % (path, name, gtype))
            if gtype == 202 and (len(dims) != 2 or not all(0 < axis <= 0xffffffff for axis in dims)):
                raise Refused("%s: tensor %s requires 2-D planes4 dimensions" % (path, name))
            be, bb = GEOMETRY[gtype]
            if dims[0] % be:
                raise Refused("%s: tensor %s row is not whole blocks" % (path, name))
            nbytes = dims[0] // be * bb
            for d in dims[1:]:
                nbytes *= d
            self.tensors.append({"name": name, "dims": dims, "type": gtype, "offset": off, "nbytes": nbytes})
        self.alignment = self.meta(ALIGN_KEY, 32)
        if self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise Refused("%s: alignment %d is not a power of two" % (path, self.alignment))
        self.data_start = (self.pos + self.alignment - 1) // self.alignment * self.alignment
        for t in self.tensors:
            if t["offset"] % self.alignment or self.data_start + t["offset"] + t["nbytes"] > self.size:
                raise Refused("%s: tensor %s escapes the file or is misaligned" % (path, t["name"]))

    def meta(self, key, default=None):
        for k, _, _, v in self.kv:
            if k == key:
                return v
        return default

    def _take(self, n):
        if self.pos + n > len(self.buf):
            raise Refused("header larger than the read window or truncated: " + self.path)
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def _u(self, fmt):
        return struct.unpack(fmt, self._take(struct.calcsize(fmt)))

    def _str(self):
        (n,) = self._u("<Q")
        return self._take(n).decode("utf-8")

    def _value(self, vt):
        if vt in SCALAR:
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q",
                   12: "<d"}[vt]
            return self._u(fmt)[0]
        if vt == 8:
            return self._str()
        if vt == 9:
            (et,) = self._u("<I")
            (n,) = self._u("<Q")
            if et in SCALAR:
                self._take(SCALAR[et] * n)
            else:
                for _ in range(n):
                    self._value(et)
            return None
        raise Refused("%s: unknown metadata value type %d" % (self.path, vt))


def pad(n, a):
    return (a - n % a) % a


def plan(first):
    paths = parts_of(first)
    heads = [Header(p) for p in paths]
    h1 = heads[0]
    if h1.meta("split.count") != len(paths):
        raise Refused("split.count %r differs from the %d parts found" % (h1.meta("split.count"), len(paths)))
    base = {k: raw for k, _, raw, _ in h1.kv}
    for i, h in enumerate(heads):
        if h.meta("split.no") != i:
            raise Refused("%s: split.no %r, expected %d" % (h.path, h.meta("split.no"), i))
        if h.alignment != h1.alignment:
            raise Refused("parts disagree on the alignment")
        for k, _, raw, _ in h.kv:
            if not k.startswith("split.") and base.get(k) != raw:
                raise Refused("%s: metadata key %s is not part 1's" % (h.path, k))
    tensors, seen = [], set()
    for i, h in enumerate(heads):
        for t in h.tensors:
            if t["name"] in seen:
                raise Refused("tensor name repeated across parts: " + t["name"])
            seen.add(t["name"])
            tensors.append(dict(t, part=i))
    if h1.meta("split.tensors.count") != len(tensors):
        raise Refused("split.tensors.count %r differs from %d tensors" % (h1.meta("split.tensors.count"), len(tensors)))
    kv = [(k, raw) for k, _, raw, _ in h1.kv if not k.startswith("split.")]
    off = 0
    for t in tensors:
        off += pad(off, h1.alignment)
        t["out_offset"] = off
        off += t["nbytes"]
    return paths, heads, kv, tensors, off


def write(first, out, receipt_path=None, plan_only=False):
    paths, heads, kv, tensors, data_bytes = plan(first)
    a = heads[0].alignment
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for _, raw in kv:
        head += raw
    for t in tensors:
        name = t["name"].encode("utf-8")
        head += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(t["dims"]))
        head += struct.pack("<%dQ" % len(t["dims"]), *t["dims"]) + struct.pack("<IQ", t["type"], t["out_offset"])
    head += b"\0" * pad(len(head), a)
    total = len(head) + data_bytes
    summary = {"tool": "tools/qwen4/gguf_join.py", "parts": [os.path.basename(p) for p in paths],
               "part_bytes": [h.size for h in heads], "tensors": len(tensors), "kv": len(kv),
               "alignment": a, "out": os.path.basename(out), "out_bytes": total}
    if plan_only:
        print(json.dumps(summary))
        return summary
    if os.path.abspath(out) in [os.path.abspath(p) for p in paths]:
        raise Refused("OUT must not be one of the parts")
    rows = []
    with open(out, "wb") as w:
        w.write(head)
        files = [open(p, "rb") for p in paths]
        try:
            for t in tensors:
                w.write(b"\0" * (len(head) + t["out_offset"] - w.tell()))
                src = files[t["part"]]
                src.seek(heads[t["part"]].data_start + t["offset"])
                left, hs = t["nbytes"], hashlib.sha256()
                while left:
                    chunk = src.read(min(left, 64 << 20))
                    if not chunk:
                        raise Refused("source part truncated at " + t["name"])
                    hs.update(chunk)
                    w.write(chunk)
                    left -= len(chunk)
                rows.append({"name": t["name"], "part": t["part"] + 1, "type": t["type"], "dims": t["dims"],
                             "bytes": t["nbytes"], "sha256": hs.hexdigest()})
        finally:
            for f in files:
                f.close()
    # Read back: the joined header must list the same tensors and every tensor's bytes must hash the same.
    j = Header(out)
    if [(t["name"], t["type"], t["dims"]) for t in j.tensors] != [(r["name"], r["type"], r["dims"]) for r in rows]:
        raise Refused("read-back tensor list differs")
    with open(out, "rb") as f:
        for t, r in zip(j.tensors, rows):
            f.seek(j.data_start + t["offset"])
            hs, left = hashlib.sha256(), t["nbytes"]
            while left:
                chunk = f.read(min(left, 64 << 20))
                hs.update(chunk)
                left -= len(chunk)
            if hs.hexdigest() != r["sha256"]:
                raise Refused("read-back bytes differ for " + t["name"])
    summary["read_back"] = "every tensor byte-identical to its part"
    summary["tensor_rows"] = rows
    if receipt_path:
        with open(receipt_path, "w") as f:
            json.dump(summary, f, indent=1)
    print("gguf_join: %d tensors from %d parts -> %s (%d bytes), read back byte-identical"
          % (len(rows), len(paths), out, total))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("first")
    ap.add_argument("out")
    ap.add_argument("--receipt")
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    try:
        write(a.first, a.out, a.receipt, a.plan_only)
    except Refused as e:
        print("gguf_join refused: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
