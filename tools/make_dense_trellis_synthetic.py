#!/usr/bin/env python3
"""Write a synthetic trellis tensor container for the dense trellis fixture.

The container has the layout make_dense_trellis_fixture.py reads (8-byte header
length, JSON header, raw tensors) with one tensor: <name>.trellis/.suh/.svh/.mul1.
Every byte comes from a counter hash of --seed and fixed exactly representable
F16 scales, so the same arguments give the same bytes on every machine. The
weights are synthetic: the result exercises geometry, decode and the projection
kernels only; it never qualifies a model, a pack or performance.

With --fixture, the TRLDNS1 fixture is built from the container by
make_dense_trellis_fixture.py in the same run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

MARKER = 0x83DCD12D
# Same limits as tests/hip_dense_trellis_tests.hip and validate() of the kernel.
MAX_INPUTS, MAX_OUTPUTS, MAX_FIXTURE_BYTES = 16384, 65536, 256 << 20


def fixture_bytes(inputs, outputs, bits, rows=8):
    count = inputs * outputs
    return (64 + count * bits // 8 + 2 * inputs + 2 * outputs + 2 * rows * inputs + 2 * count
            + 4 * rows * outputs + count // 32 * 34)


def check_geometry(inputs, outputs, bits):
    if bits not in (5, 6):
        raise ValueError("bits must be 5 or 6")
    if not (0 < inputs <= MAX_INPUTS and inputs % 128 == 0):
        raise ValueError("inputs must be a positive multiple of 128 up to 16384")
    if not (0 < outputs <= MAX_OUTPUTS and outputs % 128 == 0):
        raise ValueError("outputs must be a positive multiple of 128 up to 65536")
    if fixture_bytes(inputs, outputs, bits) > MAX_FIXTURE_BYTES:
        raise ValueError("the fixture for this geometry exceeds 256 MiB")


def counter_hash(seed, stream, count):
    """64-bit finalizer over (seed, stream, index); platform independent."""
    with np.errstate(over="ignore"):
        x = np.arange(count, dtype=np.uint64)
        x += np.uint64((seed * 0x9E3779B97F4A7C15 + stream * 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def signed_scales(seed, stream, count, exponent):
    # +-(1 + k/16) * 2^exponent, k in 0..7: exact in F16, finite, nonzero.
    h = counter_hash(seed, stream, count)
    magnitude = (1.0 + (h & np.uint64(7)).astype(np.float64) / 16.0) * 2.0 ** exponent
    sign = np.where((h >> np.uint64(3)) & np.uint64(1), -1.0, 1.0)
    return (sign * magnitude).astype("<f2")


def container(name, inputs, outputs, bits, seed):
    check_geometry(inputs, outputs, bits)
    shape = [inputs // 16, outputs // 16, 16 * bits]
    words = counter_hash(seed, 1, shape[0] * shape[1] * shape[2])
    tiles = (words >> np.uint64(24)).astype(np.uint16).astype("<u2")
    tensors = [("trellis", "I16", shape, tiles.tobytes()),
               ("suh", "F16", [inputs], signed_scales(seed, 2, inputs, 0).tobytes()),
               ("svh", "F16", [outputs], signed_scales(seed, 3, outputs, -6).tobytes()),
               ("mul1", "I32", [1], struct.pack("<I", MARKER))]
    header, offset = {}, 0
    for suffix, dtype, dims, data in tensors:
        header[name + "." + suffix] = {"dtype": dtype, "shape": dims, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"synthetic": "dense-trellis", "seed": str(seed), "model_quality_qualified": "false"}
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + b"".join(t[3] for t in tensors)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="new container path")
    ap.add_argument("--tensor", default="blk.0.attn_gate")
    ap.add_argument("--inputs", type=int, default=2048)
    ap.add_argument("--outputs", type=int, default=4096)
    ap.add_argument("--bits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--fixture", type=Path, help="also write this TRLDNS1 fixture (and its .json)")
    args = ap.parse_args(argv)
    if args.output.exists():
        raise ValueError("container output must be new")
    data = container(args.tensor, args.inputs, args.outputs, args.bits, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(data)
    print(json.dumps(dict(container=str(args.output), tensor=args.tensor, inputs=args.inputs, outputs=args.outputs,
                          bits=args.bits, seed=args.seed, container_sha256=hashlib.sha256(data).hexdigest(),
                          synthetic=True, model_quality_qualified=False)))
    if args.fixture:
        tool = Path(__file__).resolve().with_name("make_dense_trellis_fixture.py")
        subprocess.run([sys.executable, "-B", str(tool), str(args.output), args.tensor, str(args.fixture)], check=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as error:
        print("make_dense_trellis_synthetic: " + str(error), file=sys.stderr)
        sys.exit(2)
