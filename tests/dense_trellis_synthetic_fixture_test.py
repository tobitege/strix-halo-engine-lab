#!/usr/bin/env python3
"""Host checks for the synthetic width-2048 dense trellis fixture.

Covers: the container digest is pinned (byte reproducible on any machine), two
fixture builds on this machine are byte identical, the fixture header and
sections pass the same geometry contract as tests/hip_dense_trellis_tests.hip,
and invalid controls are refused. Exit 77 = numpy unavailable (skipped).
"""
import hashlib
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

try:
    import numpy  # noqa: F401
except ImportError:
    print("numpy unavailable; skipped")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
GENERATOR = TOOLS / "make_dense_trellis_synthetic.py"
# Default geometry: inputs 2048 (Qwen4-35B-A3B hidden), outputs 4096, K5, seed 20261206.
CONTAINER_SHA256 = "230183c3b572962e27340d2c22f3cca1ce8f9abc1495cd016a5459e603ee466d"


def load(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def run(*args):
    return subprocess.run([sys.executable, "-B", str(GENERATOR), *map(str, args)],
                          capture_output=True, text=True)


def parse_fixture(data):
    """Same header and section checks as run() in tests/hip_dense_trellis_tests.hip."""
    require(64 <= len(data) <= (256 << 20), "fixture file extent differs")
    magic, inputs, outputs, bits, rows, packed, q8, actual_f16, reserved = struct.unpack_from("<8sIIIIQQQ16s", data)
    require(magic == b"TRLDNS1\0", "fixture magic differs")
    require(reserved == bytes(16), "fixture reserved fields differ")
    require(inputs and inputs <= 16384 and inputs % 128 == 0 and outputs and outputs <= 65536 and outputs % 128 == 0
            and bits in (5, 6) and rows == 8 and actual_f16 <= 1 and packed == inputs * outputs * bits // 8
            and q8 == inputs * outputs // 32 * 34, "fixture geometry differs")
    count = inputs * outputs
    sections = dict(packed=packed, su=2 * inputs, sv=2 * outputs, input=2 * rows * inputs, decoded=2 * count,
                    expected=4 * rows * outputs, q8=q8)
    cursor, views = 64, {}
    for key, size in sections.items():
        require(size <= len(data) - cursor, "fixture section exceeds file")
        views[key] = data[cursor:cursor + size]
        cursor += size
    require(cursor == len(data), "fixture has unrecognized trailing data")
    return dict(inputs=inputs, outputs=outputs, bits=bits, rows=rows, actual_f16=actual_f16), views


def refused(data, message):
    try:
        parse_fixture(data)
    except AssertionError as error:
        require(str(error) == message, f"wrong refusal: {error}")
        return
    raise AssertionError("invalid fixture accepted: " + message)


def main():
    generator = load("make_dense_trellis_synthetic")
    fixture_tool = load("make_dense_trellis_fixture")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        builds = []
        for arm in ("a", "b"):
            source, fixture = tmp / arm / "synthetic.trlsrc", tmp / arm / "fixture.trldns"
            result = run(source, "--fixture", fixture)
            require(result.returncode == 0, "generator failed: " + result.stderr[-400:])
            builds.append((source.read_bytes(), fixture.read_bytes()))
        (source_a, fixture_a), (source_b, fixture_b) = builds
        digest = hashlib.sha256(source_a).hexdigest()
        print("DENSE_TRELLIS_SYNTHETIC container_sha256=" + digest)
        require(source_a == source_b, "container bytes differ between two runs")
        require(digest == CONTAINER_SHA256, "container digest differs from the pinned value")
        require(fixture_a == fixture_b, "fixture bytes differ between two runs on one machine")
        _, tiles, su, sv, inputs, outputs, bits = fixture_tool.read_container(tmp / "a" / "synthetic.trlsrc",
                                                                             "blk.0.attn_gate")
        require((inputs, outputs, bits) == (2048, 4096, 5), "container geometry differs")
        require(tiles.shape == (128, 256, 80), "trellis tile shape differs")
        shape, views = parse_fixture(fixture_a)
        require(shape == dict(inputs=2048, outputs=4096, bits=5, rows=8, actual_f16=0), "fixture header differs")
        require(views["packed"] == tiles.astype("<u2").tobytes(), "packed section differs from the container")
        require(views["su"] == su.astype("<f2").tobytes() and views["sv"] == sv.astype("<f2").tobytes(),
                "scale sections differ from the container")
        expected = numpy.frombuffer(views["expected"], "<f4")
        require(numpy.isfinite(expected).all() and numpy.count_nonzero(expected) == expected.size,
                "expected outputs are not finite and nonzero")
        decoded = numpy.frombuffer(views["decoded"], "<f2")
        require(numpy.isfinite(decoded).all(), "decoded section is not finite")
        print("DENSE_TRELLIS_SYNTHETIC fixture_sha256=" + hashlib.sha256(fixture_a).hexdigest()
              + f" bytes={len(fixture_a)} inputs=2048 outputs=4096 bits=5 rows=8")

        # Invalid controls: geometry the kernel refuses, a wrong codebook marker,
        # and damaged fixtures the device test must refuse before any launch.
        for bad in (["--inputs", "2000"], ["--outputs", "4000"], ["--bits", "4"], ["--inputs", "16512"]):
            result = run(tmp / ("bad" + "_".join(bad)), *bad)
            require(result.returncode == 2 and not (tmp / ("bad" + "_".join(bad))).exists(),
                    "invalid geometry accepted: " + " ".join(bad))
        require(run(tmp / "a" / "synthetic.trlsrc").returncode == 2, "existing container overwritten")
        marker = bytearray(source_a)
        at = marker.rfind(struct.pack("<I", generator.MARKER))
        marker[at] ^= 1
        (tmp / "marker.trlsrc").write_bytes(marker)
        try:
            fixture_tool.read_container(tmp / "marker.trlsrc", "blk.0.attn_gate")
            raise AssertionError("wrong codebook marker accepted")
        except ValueError as error:
            require("codebook" in str(error), f"wrong refusal: {error}")
        refused(fixture_a[:-1], "fixture section exceeds file")
        refused(fixture_a + b"\0", "fixture has unrecognized trailing data")
        refused(b"TRLDNS2\0" + fixture_a[8:], "fixture magic differs")
        refused(fixture_a[:48] + b"\1" + fixture_a[49:], "fixture reserved fields differ")
        refused(fixture_a[:20] + struct.pack("<I", 7) + fixture_a[24:], "fixture geometry differs")
    print("DENSE_TRELLIS_SYNTHETIC PASS (pinned container, reproducible fixture, 11 invalid controls refused)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
