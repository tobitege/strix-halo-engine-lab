"""Fixture for the offline affine4 refitter, with a BF16 projection oracle."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def pack(dtype, numbers):
    return struct.pack(f"<{len(numbers)}{dtype}", *numbers)


def safetensors(path, tensors, meta=None):
    header = {}
    if meta:
        header["__metadata__"] = meta
    payload = bytearray()
    for name, (dtype, shape, contents) in tensors.items():
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(payload), len(payload) + len(contents)])
        payload.extend(contents)
    raw = json.dumps(header).encode()
    path.write_bytes(pack("Q", [len(raw)]) + raw + payload)


def read_tensors(path):
    raw = path.read_bytes()
    size = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:8 + size])
    payload = raw[8 + size:]
    return header, {name: payload[t["data_offsets"][0]:t["data_offsets"][1]]
                    for name, t in header.items() if name != "__metadata__"}


def bf16(x):
    bits = struct.unpack("<I", pack("f", [x]))[0]
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def from_bf16(bits):
    return struct.unpack("<f", pack("I", [bits << 16]))[0]


def run(*args, fail=None):
    p = subprocess.run(args, text=True, capture_output=True, check=False)
    if fail:
        assert p.returncode and fail in p.stderr, (args, p.stdout, p.stderr)
    else:
        assert p.returncode == 0, (args, p.stdout, p.stderr)


def moments(tool, root, name, input_ids, rows):
    capture = root / name
    capture.mkdir()
    (capture / "index.tsv").write_text("0 mix.0.gate\n1 mix.0.up\n")
    (capture / "sites.tsv").write_text("0 1 # width 32\n")
    (capture / "in-0.f32").write_bytes(pack("f", [v for row in rows for v in row]))
    (capture / "ids").write_text(" ".join(str(i) for i in input_ids))
    prefix = root / name
    run(tool, "--out-prefix", prefix, "--layout", "diagonal", "--run", capture, capture / "ids")
    return root / (name + ".L0.moments")


def score(parts, physical_ref, rows, diagonal):
    table = struct.unpack("<1024e", parts["mix.table"])
    tags = parts["mix.tags"]
    codes = parts["mix.packed"]
    row_scales = struct.unpack(f"<{rows * 2}e", parts["mix.scales"])
    score = 0.0
    for row in range(rows):
        for col in range(32):
            offset = row * 32 + col
            tag = tags[offset // 16]
            step, bias = table[tag * 2:tag * 2 + 2]
            code = (codes[offset // 2] >> (4 * (offset % 2))) & 15
            value = from_bf16(bf16(row_scales[row] * (step * code + bias)))
            score += diagonal[col] * (value - physical_ref[offset]) ** 2
    return score


def check_mxfp8_seed(refit, capture, root, manifest):
    # Powers of two encoded independently as E4M3, with distinct scales and row order.
    checkpoint = root / "mxfp8.safetensors"
    row = bytes([0x38, 0x40, 0xc4, 0x44, 0x48, 0xcb, 0x4d, 0xcf] * 4)
    values = [1.0, 2.0, -3.0, 3.0, 4.0, -5.5, 6.5, -7.5] * 4
    mxfp8_scales = [122, 123, 124, 125]
    logical = [value * 2.0 ** (exp - 127) for exp in mxfp8_scales for value in values]
    physical = [logical[r * 32 + c] for r in (0, 2, 1, 3) for c in range(32)]
    safetensors(checkpoint, {
        "mxfp8": ("F8_E4M3", [2, 4, 32], row * 8),
        "scales": ("U8", [2, 4, 1], bytes(mxfp8_scales * 2)),
    })
    plan = root / "mxfp8-plan.json"
    seed = root / "mxseed"
    plan.write_text(json.dumps({
        "format": "strix-moe-affine4-refit/v1",
        "banks": [{"source": "mxseed/layer.safetensors", "metadata": {"source": "mx"},
                   "projections": [{"prefix": "mix", "reference": checkpoint.name, "tensor": "mxfp8",
                                    "reference_scales": "scales", "consumer": "mix.{expert}.gate",
                                    "shared_consumer": "mix.{expert}.up",
                                    "reference_order": "split-to-interleaved"}]}],
    }))
    run(refit, "seed", plan, seed)
    repeat = root / "seed4"
    run(refit, "seed", plan, repeat, "--threads", "4")
    assert (seed / "layer.safetensors").read_bytes() == (repeat / "layer.safetensors").read_bytes()
    assert (seed / "seed.json").read_bytes() == (repeat / "seed.json").read_bytes()
    header, parts = read_tensors(seed / "layer.safetensors")
    assert header["__metadata__"] == {"source": "mx"}
    receipt = json.loads((seed / "seed.json").read_bytes())["banks"][0]["projections"][0]
    assert receipt["values"] == 256
    assert receipt["energy"] == 2 * sum(value * value for value in physical)
    assert abs(receipt["squared_error"] - 2 * score(parts, physical, 4, [1.0] * 32)) < 1e-8

    fit = moments(capture, root, "mxfp8-fit", [121, 122], [[1.0] * 32])
    out = root / "mxout"
    run(refit, plan, fit, manifest, out)
    after = json.loads((out / "refit.json").read_bytes())["banks"][0]["projections"][0]
    assert after["fitted"] == 1 and after["fit_after"] <= after["fit_before"]
    assert abs(after["fit_before"] - receipt["squared_error"] / 2) < 1e-8

    safetensors(checkpoint, {"mxfp8": ("F8_E4M3", [2, 4, 32], row * 8),
                             "scales": ("U8", [2, 4, 1], bytes([255] * 8))})
    bad = root / "bad-seed"
    run(refit, "seed", plan, bad, fail="block scale must be finite")
    assert not bad.exists() and not (root / "bad-seed.tmp").exists()


def check_full_expert_inventory(refit, capture, root, manifest):
    # Exercise strict coverage and all banks with a small projection geometry.
    data = root / "inventory"
    data.mkdir()
    index, sites, banks, target = [], [], [], {}
    for layer in range(20, 24):
        seed = data / f"layer{layer}-c1.safetensors"
        projections, planes = [], {}
        for prefix in ("w13", "w2"):
            stem = f"model.{layer}.{prefix}"
            projections.append(dict(prefix=prefix, reference="bf16.safetensors",
                                    tensor=stem, consumer=stem + ".{expert}"))
            n = 128
            planes.update({
                prefix + ".packed": ("U8", [n, 1, 8], b"\x10\x32\x54\x76\x98\xba\xdc\xfe" * n),
                prefix + ".tags": ("U8", [n, 1, 1], bytes(n)),
                prefix + ".scales": ("F16", [n, 1], pack("e", [1.0] * n)),
                prefix + ".table": ("F16", [n, 256, 2], pack("e", [1.0, 0.0] + [0.0] * 510) * n),
            })
            target[stem] = ("BF16", [n, 1, 16], pack("H", [bf16(0.5 * j - 1) for j in range(16)] * n))
            for expert in range(n):
                site = len(index)
                index.append(f"{site} {stem}.{expert}\n")
                sites.append(f"{site} # width 16\n")
                (data / f"in-{site}.f32").write_bytes(pack("f", [1.0] * 16))
        safetensors(seed, planes, {"layer": str(layer), "experts": "128"})
        banks.append(dict(source=seed.name, projections=projections))
    safetensors(data / "bf16.safetensors", target)
    (data / "index.tsv").write_text("".join(index))
    (data / "sites.tsv").write_text("".join(sites))
    (data / "ids").write_text("49 50 51\n")
    run(capture, "--out-prefix", data / "fit", "--layout", "diagonal", "--run", data, data / "ids")
    plan = data / "plan.json"
    plan.write_text(json.dumps(dict(format="strix-moe-affine4-refit/v1", banks=banks)))
    out = data / "output"
    run(refit, plan, data / "fit.L0.moments", manifest, out, "--threads", "4", "--require-all")
    receipt = json.loads((out / "refit.json").read_bytes())
    all_projections = [projection for bank in receipt["banks"] for projection in bank["projections"]]
    assert len(all_projections) == 8
    for projection in all_projections:
        assert projection["fitted"] == projection["changed"] == 128
        assert projection["fit_after"] == 0.0 and projection["fit_before"] > 0.0


def main():
    refit, capture = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        n, rows, cols = 2, 4, 32
        meta = {"format": "fixture-affine4", "checkpoint_revision": "fixture-r1"}
        seed = root / "layer.safetensors"
        ref = root / "reference.safetensors"
        # Physical seed order alternates the rows of two logical halves.
        codes = bytes([(j % 16) | (((j + 1) % 16) << 4) for j in range(0, cols, 2)] * (n * rows))
        tags = bytes([0, 0, 0, 1, 0, 0, 0, 1] * n)
        table = pack("e", [0.25, -0.75, 0.0625, 0.125] + [0.0] * 508) * n
        safetensors(seed, {
            "mix.packed": ("U8", [n, rows, cols // 2], codes),
            "mix.tags": ("U8", [n, rows, cols // 16], tags),
            "mix.scales": ("F16", [n, rows], pack("e", [1.0, 2.0, 0.5, 1.0] * n)),
            "mix.table": ("F16", [n, 256, 2], table),
            "other": ("U8", [4], b"abcd"),
        }, meta)
        physical = [from_bf16(bf16(0.125 * (col % 16) + (0.25 if col < 16 else -0.5) + row * 0.25))
                    for row in range(rows) for col in range(cols)]
        logical = [physical[row * cols + col] for row in (0, 2, 1, 3) for col in range(cols)]
        safetensors(ref, {"bf16": ("BF16", [n, rows, cols], pack("H", list(map(bf16, logical)) * n))})

        manifest = root / "heldout.tsv"
        (root / "heldout.ids").write_text("301 302\n")
        manifest.write_text("held 2 heldout.ids\n")
        plan = root / "plan.json"
        plan.write_text(json.dumps({
            "format": "strix-moe-affine4-refit/v1",
            "banks": [{"source": seed.name, "projections": [{
                "prefix": "mix", "reference": ref.name, "tensor": "bf16",
                "consumer": "mix.{expert}.gate", "shared_consumer": "mix.{expert}.up",
                "reference_order": "split-to-interleaved",
            }]}],
        }))
        fit_rows = [[1.0 + col % 3 for col in range(cols)], [0.0 if col % 2 else 4.0 for col in range(cols)]]
        eval_rows = [[0.5 + (col % 4) for col in range(cols)]]
        fit = moments(capture, root, "fit", [20, 33], fit_rows)
        evaluate = moments(capture, root, "eval", [81, 80], eval_rows)

        before_header, before_payload = read_tensors(seed)
        immutable_seed = seed.read_bytes()
        for workers in (1, 4):
            out = root / f"out{workers}"
            run(refit, plan, fit, manifest, out, "--eval", evaluate, "--threads", str(workers))
        out = root / "out4"
        bank = out / seed.name
        header, payload = read_tensors(bank)
        assert before_header == header and before_payload["other"] == payload["other"]
        assert before_payload["mix.scales"] == payload["mix.scales"]
        for name, stride in [("mix.packed", 64), ("mix.tags", 8), ("mix.table", 1024)]:
            assert before_payload[name][stride:] == payload[name][stride:], name
        assert seed.read_bytes() == immutable_seed
        assert bank.read_bytes() == (root / "out1" / seed.name).read_bytes()
        assert (out / "refit.json").read_bytes() == (root / "out1" / "refit.json").read_bytes()

        projection = json.loads((out / "refit.json").read_bytes())["banks"][0]["projections"][0]
        assert projection["fitted"] == projection["changed"] == projection["evaluated"] == 1
        for split, inputs in (("fit", fit_rows), ("eval", eval_rows)):
            diagonal = [sum(row[col] ** 2 for row in inputs) for col in range(cols)]
            old_error = score(before_payload, physical, rows, diagonal)
            new_error = score(payload, physical, rows, diagonal)
            assert abs(old_error - projection[f"{split}_before"]) < 1e-8
            assert abs(new_error - projection[f"{split}_after"]) < 1e-8
            assert new_error < old_error, (split, old_error, new_error)

        refused = root / "refused"
        run(refit, plan, fit, manifest, refused, "--require-all", fail="too few calibration rows")
        assert not refused.exists() and not (root / "refused.tmp").exists()
        run(refit, plan, fit, manifest, refused, "--eval", fit, fail="share window")
        assert not refused.exists()
        run(refit, plan, fit, manifest, out, fail="already exists")
        assert seed.read_bytes() == immutable_seed
        check_full_expert_inventory(refit, capture, root, manifest)
        check_mxfp8_seed(refit, capture, root, manifest)


if __name__ == "__main__":
    main()
