#!/usr/bin/env python3
"""Re-lay a published Qwen4 MTP GGUF into the engine's MTP sidecar census, losslessly.

The engine binds an MTP sidecar only in the closed census of src/qwen35/mtp/mtp_sidecar_binding.cpp specs() (the
form tools/qwen4/convert.py --mtp-out writes). A published MTP GGUF of the same release can carry the same weights in
another packaging; this tool maps it onto a TEMPLATE sidecar (any engine sidecar of the same model, e.g. an earlier
convert.py --mtp-out output) by byte copy only, no dequantise / requantise:
  - metadata: every key/value entry of TEMPLATE copied byte for byte (architecture, geometry, rope, tokenizer and the
    `nextn_shared_target_tensors` flag), except `general.source`, which names this re-layout;
  - tensors: TEMPLATE's tensor infos in TEMPLATE's order; each tensor's data bytes come from PUBLISHED:
      * same name, same ggml type and dimensions: copied unchanged;
      * `P_down.weight` / `P_inject.weight` from a fused `P_down_inject.weight` (rows = down rows then inject rows,
        same row width and type): a whole-row byte slice, so each part keeps its exact quantised blocks;
  - PUBLISHED tensors left over are refused, except `token_embd.weight` / `output.weight` when TEMPLATE declares the
    shared target tensors (the engine borrows the target's embedding and head at load). Dropping them asserts that the
    published copies ARE the target's tensors, so it needs `--target TARGET.gguf` (the target model the drafter binds):
    each dropped tensor must exist there with the same dimensions and be byte-identical (same ggml type) or agree in
    value (dequantised: relative RMS difference and mean per-row cosine, limits below; a cross-type check cannot
    resolve a change smaller than the quantisation noise, the receipt records the numbers). `--unverified-shared`
    drops them without the check (the receipt says so);
  - norm convention: a 1-D F32 tensor whose mean differs from TEMPLATE's by >= 0.5 is refused (a +1 re-base applied
    by one converter and not the other moves the mean by 1; a fine-tune of the same weights does not).
The receipt (JSON) lists every tensor with its source name, row range and the sha256 of its bytes, read back from OUT.

  python tools/qwen4/mtp_relayout.py PUBLISHED.gguf TEMPLATE.gguf OUT.gguf [--target TARGET.gguf | --unverified-shared]
      [--receipt OUT.json] [--plan-only]
  python tools/qwen4/mtp_relayout.py --verify-shared PUBLISHED.gguf TARGET.gguf [--receipt OUT.json]
      (the shared-tensor check alone, e.g. for a sidecar re-laid earlier whose published file is at hand)
"""
import argparse, hashlib, json, os, struct, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_join import GEOMETRY, Header, Refused, pad  # noqa: E402

SOURCE_KEY = "general.source"
SHARED_KEY_SUFFIX = ".nextn_shared_target_tensors"
SHARED_TARGET_TENSORS = ("token_embd.weight", "output.weight")
FUSED_PARTS = (("_down.weight", 0), ("_inject.weight", 1))
NORM_MEAN_LIMIT = 0.5
# Shared-tensor value check (dequantised published vs target): relative RMS difference limits. Same ggml type with other
# bytes = another quantiser's rounding of the same values; across types = the two quantisation noises.
SAME_TYPE_REL_RMS_LIMIT = 0.02
CROSS_TYPE_REL_RMS_LIMIT = 0.2
ROW_COSINE_MEAN_LIMIT = 0.98
IQ4_NL_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def row_bytes(t):
    be, bb = GEOMETRY[t["type"]]
    return t["dims"][0] // be * bb


def rows_of(t):
    n = 1
    for d in t["dims"][1:]:
        n *= d
    return n


def kv_string(key, value):
    k, v = key.encode("utf-8"), value.encode("utf-8")
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v


def f32_mean(path, data_start, t):
    with open(path, "rb") as f:
        f.seek(data_start + t["offset"])
        b = f.read(t["nbytes"])
    vals = struct.unpack("<%df" % (len(b) // 4), b)
    return sum(vals) / len(vals)


def dequantize_rows(np, raw, ggml_type, width):
    """float32 [rows, width] of whole rows of a supported ggml type (F32, F16, BF16, Q4_0, Q8_0, Q6_K, IQ4_NL)."""
    b = np.frombuffer(raw, dtype=np.uint8)
    if ggml_type == 0:
        return b.view(np.float32).reshape(-1, width).copy()
    if ggml_type == 1:
        return b.view(np.float16).astype(np.float32).reshape(-1, width)
    if ggml_type == 30:
        return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, width)
    if ggml_type in (2, 8, 20):
        blk = b.reshape(-1, GEOMETRY[ggml_type][1])
        d = blk[:, :2].copy().view(np.float16).astype(np.float32)
        if ggml_type == 8:
            q = blk[:, 2:].copy().view(np.int8).astype(np.float32)
        else:
            lo, hi = blk[:, 2:] & 0x0F, blk[:, 2:] >> 4
            if ggml_type == 2:
                q = np.concatenate([lo, hi], axis=1).astype(np.float32) - 8.0
            else:
                table = np.array(IQ4_NL_VALUES, dtype=np.float32)
                q = np.concatenate([table[lo], table[hi]], axis=1)
        return (q * d).reshape(-1, width)
    if ggml_type == 14:  # Q6_K: ql[128] qh[64] scales[16] d(f16); two halves of 128 values, 16 values per scale
        blk = b.reshape(-1, 210)
        ql, qh = blk[:, :128].astype(np.int32), blk[:, 128:192].astype(np.int32)
        sc = blk[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = blk[:, 208:210].copy().view(np.float16).astype(np.float32)
        out = np.empty((blk.shape[0], 256), dtype=np.float32)
        for h in range(2):
            l0, l1, hh = ql[:, 64 * h:64 * h + 32], ql[:, 64 * h + 32:64 * h + 64], qh[:, 32 * h:32 * h + 32]
            qs = (((l0 & 15) | (((hh >> 0) & 3) << 4)) - 32, ((l1 & 15) | (((hh >> 2) & 3) << 4)) - 32,
                  ((l0 >> 4) | (((hh >> 4) & 3) << 4)) - 32, ((l1 >> 4) | (((hh >> 6) & 3) << 4)) - 32)
            for k, q in enumerate(qs):
                for half in range(2):
                    col, si = 128 * h + 32 * k + 16 * half, 8 * h + 2 * k + half
                    out[:, col:col + 16] = d * sc[:, si:si + 1] * q[:, 16 * half:16 * half + 16]
        return out.reshape(-1, width)
    raise Refused("no value comparison for ggml type %d" % ggml_type)


def verify_shared(published, target, names):
    """Each named PUBLISHED tensor against the TARGET tensor of the same name: one record per tensor, or Refused."""
    pub, tgt = Header(published), Header(target)
    by_pub, by_tgt = {t["name"]: t for t in pub.tensors}, {t["name"]: t for t in tgt.tensors}
    records = []
    for name in names:
        a, b = by_pub.get(name), by_tgt.get(name)
        if a is None or b is None:
            raise Refused("%s is missing in %s" % (name, "PUBLISHED" if a is None else "TARGET"))
        if a["dims"] != b["dims"]:
            raise Refused("%s: published dims %s, target dims %s" % (name, a["dims"], b["dims"]))
        rec = {"name": name, "published_type": a["type"], "target_type": b["type"], "dims": a["dims"]}
        same = a["type"] == b["type"]
        if same:
            ha, hb = hashlib.sha256(), hashlib.sha256()
            with open(published, "rb") as fa, open(target, "rb") as fb:
                fa.seek(pub.data_start + a["offset"])
                fb.seek(tgt.data_start + b["offset"])
                left = a["nbytes"]
                while left:
                    n = min(left, 64 << 20)
                    ha.update(fa.read(n))
                    hb.update(fb.read(n))
                    left -= n
            rec.update(published_sha256=ha.hexdigest(), target_sha256=hb.hexdigest())
            if ha.digest() == hb.digest():
                rec["verdict"] = "bytes-equal"
                records.append(rec)
                continue
        try:
            import numpy as np
        except ImportError:
            raise Refused("%s: the value comparison needs numpy" % name)
        width, rows, ra, rb = a["dims"][0], rows_of(a), row_bytes(a), row_bytes(b)
        step = max(1, (32 << 20) // max(ra, rb))
        diff2 = ref2 = cos_sum = 0.0
        cos_min, cos_rows = 1.0, 0
        with open(published, "rb") as fa, open(target, "rb") as fb:
            for r0 in range(0, rows, step):
                n = min(step, rows - r0)
                fa.seek(pub.data_start + a["offset"] + r0 * ra)
                fb.seek(tgt.data_start + b["offset"] + r0 * rb)
                x = dequantize_rows(np, fa.read(n * ra), a["type"], width).astype(np.float64)
                y = dequantize_rows(np, fb.read(n * rb), b["type"], width).astype(np.float64)
                diff2 += float(((x - y) ** 2).sum())
                ref2 += float((y ** 2).sum())
                nx, ny = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
                live = (nx > 0) & (ny > 0)
                if live.any():
                    cos = (x[live] * y[live]).sum(axis=1) / (nx[live] * ny[live])
                    cos_sum += float(cos.sum())
                    cos_min = min(cos_min, float(cos.min()))
                    cos_rows += int(live.sum())
        rel = (diff2 / ref2) ** 0.5 if ref2 > 0 else (0.0 if diff2 == 0 else float("inf"))
        limit = SAME_TYPE_REL_RMS_LIMIT if same else CROSS_TYPE_REL_RMS_LIMIT
        cos_mean = cos_sum / cos_rows if cos_rows else 1.0
        rec.update(rel_rms=rel, rel_rms_limit=limit, row_cosine_mean=cos_mean, row_cosine_min=cos_min,
                   rows_compared=cos_rows, verdict="values-agree")
        if not (rel <= limit and cos_mean >= ROW_COSINE_MEAN_LIMIT):  # NaN (a non-finite scale) fails too
            raise Refused("%s: the published copy is not the target's tensor (rel_rms %.4f, limit %.3f; row cosine "
                          "mean %.4f, limit %.2f; types %d / %d)" % (name, rel, limit, cos_mean, ROW_COSINE_MEAN_LIMIT,
                                                                     a["type"], b["type"]))
        records.append(rec)
    return records


def plan(published, template):
    pub, tpl = Header(published), Header(template)
    if pub.alignment != tpl.alignment:
        raise Refused("PUBLISHED and TEMPLATE disagree on the alignment")
    by_name = {t["name"]: t for t in pub.tensors}
    used, items = set(), []
    for t in tpl.tensors:
        src, r0 = by_name.get(t["name"]), 0
        if src is None:
            for suffix, part in FUSED_PARTS:
                if not t["name"].endswith(suffix):
                    continue
                fused_name = t["name"][:-len(suffix)] + "_down_inject.weight"
                sibling_name = t["name"][:-len(suffix)] + FUSED_PARTS[1 - part][0]
                fused, sibling = by_name.get(fused_name), next((x for x in tpl.tensors if x["name"] == sibling_name), None)
                if fused is None or sibling is None:
                    break
                if (len(fused["dims"]) != 2 or fused["type"] != t["type"] or sibling["type"] != t["type"] or
                        fused["dims"][0] != t["dims"][0] or sibling["dims"][0] != t["dims"][0] or len(t["dims"]) != 2 or
                        len(sibling["dims"]) != 2):
                    raise Refused("fused %s does not split into %s by whole rows" % (fused_name, t["name"]))
                down, inject = (t, sibling) if part == 0 else (sibling, t)
                if rows_of(down) + rows_of(inject) != rows_of(fused):
                    raise Refused("fused %s has %d rows, the template parts %d + %d"
                                  % (fused_name, rows_of(fused), rows_of(down), rows_of(inject)))
                src, r0 = fused, (0 if part == 0 else rows_of(down))
                break
        if src is None:
            raise Refused("PUBLISHED has no source for template tensor " + t["name"])
        if src["name"] == t["name"] and (src["type"] != t["type"] or src["dims"] != t["dims"]):
            raise Refused("%s: type/dims %d %s differ from the template's %d %s"
                          % (t["name"], src["type"], src["dims"], t["type"], t["dims"]))
        if t["type"] == 0 and len(t["dims"]) == 1:
            dm = abs(f32_mean(published, pub.data_start, src) - f32_mean(template, tpl.data_start, t))
            if dm >= NORM_MEAN_LIMIT:
                raise Refused("%s: mean differs from the template's by %.3f (norm convention, e.g. +1 re-base)"
                              % (t["name"], dm))
        used.add(src["name"])
        rb = row_bytes(t)
        items.append({"name": t["name"], "type": t["type"], "dims": t["dims"], "nbytes": t["nbytes"],
                      "source": src["name"], "rows": [r0, r0 + rows_of(t)],
                      "src_offset": pub.data_start + src["offset"] + r0 * rb})
    shared = any(k.endswith(SHARED_KEY_SUFFIX) and v == 1 for k, _, _, v in tpl.kv)
    for t in pub.tensors:
        if t["name"] in used:
            continue
        if not (shared and t["name"] in SHARED_TARGET_TENSORS):
            raise Refused("PUBLISHED tensor %s has no place in the template census" % t["name"])
    source = kv_string(SOURCE_KEY, "published MTP GGUF %s re-laid by tools/qwen4/mtp_relayout.py"
                       % os.path.basename(published))
    kv = [(k, source if k == SOURCE_KEY else raw) for k, _, raw, _ in tpl.kv]
    if all(k != SOURCE_KEY for k, _ in kv):
        kv.append((SOURCE_KEY, source))
    off = 0
    for it in items:
        off += pad(off, tpl.alignment)
        it["out_offset"] = off
        off += it["nbytes"]
    dropped = sorted(t["name"] for t in pub.tensors if t["name"] not in used)
    return pub, tpl, kv, items, off, dropped


def write(published, template, out, receipt_path=None, plan_only=False, target=None, unverified_shared=False):
    pub, tpl, kv, items, data_bytes, dropped = plan(published, template)
    if dropped and not target and not unverified_shared:
        raise Refused("dropping the published %s asserts they are the target's tensors: give --target TARGET.gguf "
                      "(checked) or --unverified-shared" % ", ".join(dropped))
    shared_check = verify_shared(published, target, dropped) if dropped and target else []
    a = tpl.alignment
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(items), len(kv)))
    for _, raw in kv:
        head += raw
    for it in items:
        name = it["name"].encode("utf-8")
        head += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(it["dims"]))
        head += struct.pack("<%dQ" % len(it["dims"]), *it["dims"]) + struct.pack("<IQ", it["type"], it["out_offset"])
    head += b"\0" * pad(len(head), a)
    total = len(head) + data_bytes
    summary = {"tool": "tools/qwen4/mtp_relayout.py", "published": os.path.basename(published),
               "published_bytes": pub.size, "template": os.path.basename(template), "tensors": len(items),
               "kv": len(kv), "alignment": a, "dropped_shared_target_tensors": dropped,
               "out": os.path.basename(out), "out_bytes": total,
               "shared_target_check": ({"target": os.path.basename(target), "tensors": shared_check} if dropped and target
                                       else "unverified" if dropped else "none dropped")}
    if plan_only:
        print(json.dumps(summary))
        return summary
    if os.path.abspath(out) in (os.path.abspath(published), os.path.abspath(template)):
        raise Refused("OUT must not be an input")
    rows = []
    with open(out, "wb") as w, open(published, "rb") as src:
        w.write(head)
        for it in items:
            w.write(b"\0" * (len(head) + it["out_offset"] - w.tell()))
            src.seek(it["src_offset"])
            left, hs = it["nbytes"], hashlib.sha256()
            while left:
                chunk = src.read(min(left, 64 << 20))
                if not chunk:
                    raise Refused("PUBLISHED truncated at " + it["name"])
                hs.update(chunk)
                w.write(chunk)
                left -= len(chunk)
            rows.append({"name": it["name"], "source": it["source"], "rows": it["rows"], "type": it["type"],
                         "dims": it["dims"], "bytes": it["nbytes"], "sha256": hs.hexdigest()})
    o = Header(out)
    if [(t["name"], t["type"], t["dims"]) for t in o.tensors] != [(t["name"], t["type"], t["dims"]) for t in tpl.tensors]:
        raise Refused("read-back tensor list differs from the template census")
    with open(out, "rb") as f:
        for t, r in zip(o.tensors, rows):
            f.seek(o.data_start + t["offset"])
            hs, left = hashlib.sha256(), t["nbytes"]
            while left:
                chunk = f.read(min(left, 64 << 20))
                hs.update(chunk)
                left -= len(chunk)
            if hs.hexdigest() != r["sha256"]:
                raise Refused("read-back bytes differ for " + t["name"])
    summary["read_back"] = "template census; every tensor byte-identical to its published rows"
    summary["tensor_rows"] = rows
    if receipt_path:
        with open(receipt_path, "w") as f:
            json.dump(summary, f, indent=1)
    print("mtp_relayout: %d tensors (%d dropped shared target tensors) -> %s (%d bytes), read back byte-identical"
          % (len(rows), len(dropped), out, total))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("published")
    ap.add_argument("template", help="TEMPLATE.gguf (with --verify-shared: TARGET.gguf)")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--receipt")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--target", help="target model GGUF: each dropped shared tensor must be the target's")
    ap.add_argument("--unverified-shared", action="store_true", help="drop the shared target tensors unchecked")
    ap.add_argument("--verify-shared", action="store_true",
                    help="only check PUBLISHED's token_embd/output against TARGET (the second positional)")
    args = ap.parse_args(argv)
    try:
        if args.verify_shared:
            names = [t["name"] for t in Header(args.published).tensors if t["name"] in SHARED_TARGET_TENSORS]
            if not names:
                raise Refused("PUBLISHED carries no shared target tensor")
            records = verify_shared(args.published, args.template, names)
            if args.receipt:
                with open(args.receipt, "w") as f:
                    json.dump({"tool": "tools/qwen4/mtp_relayout.py --verify-shared",
                               "published": os.path.basename(args.published),
                               "target": os.path.basename(args.template), "tensors": records}, f, indent=1)
            for r in records:
                print("mtp_relayout: shared %s %s" % (r["name"], json.dumps({k: v for k, v in r.items() if k != "name"})))
            return 0
        if not args.out:
            raise Refused("OUT is required")
        if args.target and args.unverified_shared:
            raise Refused("--target and --unverified-shared exclude each other")
        write(args.published, args.template, args.out, args.receipt, args.plan_only, args.target,
              args.unverified_shared)
    except Refused as e:
        print("mtp_relayout: refused: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
