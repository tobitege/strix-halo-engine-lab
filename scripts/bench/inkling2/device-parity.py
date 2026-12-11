#!/usr/bin/env python3
"""Run the short Inkling 2 Mini HIP text and cache gate with a pinned reference pack."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time


POSITIONS = (1023, 1024, 1025)
PROMPT_ROWS = 2052
VOCAB = 200058
ROW = struct.Struct(f"<{VOCAB}f")
ARMS = ("prefill", "decode")
OPERATOR_TESTS = (
    "attention-prepare", "attention-projected-bias", "attention", "short-conv", "residual", "grouped",
)
STATE_PASS = re.compile(r"^PASS Inkling Mini qualification positions=1023,1024,1025 ring=[1-9][0-9]* "
                        r"restore=bitwise discard=bitwise partial=bitwise continuation=bitwise$", re.MULTILINE)


def score_rows(path):
    data = path.read_bytes()
    if len(data) != len(POSITIONS) * ROW.size:
        raise ValueError(f"{path.name}: expected three full little-endian FP32 rows")
    rows = tuple(ROW.iter_unpack(data))
    if any(not all(map(math.isfinite, row)) or not any(row) for row in rows):
        raise ValueError(f"{path.name}: unusable score row")
    return rows


def compare(actual, reference, abs_limit, rel_limit):
    for position, got, expected in zip(POSITIONS, actual, reference):
        diffs = [a - b for a, b in zip(got, expected)]
        absolute = max(map(abs, diffs))
        relative = math.sqrt(math.fsum(d*d for d in diffs) / math.fsum(v*v for v in expected))
        got_id = got.index(max(got))
        expected_id = expected.index(max(expected))
        yield dict(position=position, max_abs=absolute, rel_l2=relative, actual_id=got_id, expected_id=expected_id,
                   passed=absolute <= abs_limit and relative <= rel_limit and got_id == expected_id)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference_pack(path):
    info = json.loads((path / "reference.json").read_text(encoding="utf-8"))
    prompt = (path / "prompt.ids").read_bytes()
    ids = list(map(int, prompt.split()))
    if len(ids) != PROMPT_ROWS or min(ids) < 0 or max(ids) >= VOCAB:
        raise ValueError("reference pack needs exactly 2052 valid teacher IDs")
    files = ("prompt.ids", *(f"{arm}.f32" for arm in ARMS))
    if (info["schema"] != "inkling2-mini-boundary/v1" or info["positions"] != list(POSITIONS)
            or not isinstance(info["reference_revision"], str) or not info["reference_revision"].strip()
            or not re.fullmatch(r"ed40e7d[0-9a-f]{0,57}", info["checkpoint_revision"])
            or any(digest((path / name).read_bytes()) != info["sha256"][name] for name in files)):
        raise ValueError("reference provenance or file digests differ from reference.json")
    return prompt, info, {arm: score_rows(path / f"{arm}.f32") for arm in ARMS}


def execute(command, log, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("180-second qualification budget expired")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("STRIX_") or key in ("STRIX_DEVICE", "STRIX_DEVICES")}
    with log.open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=remaining, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory of prebuilt HIP fixtures")
    parser.add_argument("checkpoint", type=Path, help="pinned model shard")
    parser.add_argument("ref", type=Path, help="directory of pinned teacher IDs and independent scores")
    parser.add_argument("out", type=Path, help="new directory for local receipts")
    parser.add_argument("--max-abs", type=float, required=True)
    parser.add_argument("--max-rel-l2", type=float, required=True)
    parser.add_argument("--check-inputs", action="store_true", help="validate inputs without starting a device process")
    args = parser.parse_args()
    try:
        if any(not math.isfinite(limit) or limit < 0 for limit in (args.max_abs, args.max_rel_l2)):
            raise ValueError("declare finite nonnegative limits before running")
        if not args.checkpoint.is_file():
            raise ValueError("checkpoint shard is missing")
        prompt, info, expected = reference_pack(args.ref)
        operators = [args.build.resolve() / f"strix-hip-inkling2-mini-{name}-test" for name in OPERATOR_TESTS]
        verify = args.build.resolve() / "strix-hip-inkling2-mini-verify-rows-test"
        for binary in (*operators, verify):
            if not binary.is_file():
                raise ValueError(f"missing built fixture {binary.name}")
        if args.check_inputs:
            print("HIP qualification inputs validated")
            return 0
        args.out.mkdir()
        (args.out / "prompt.ids").write_bytes(prompt)
        manifest = args.out / "window.tsv"
        manifest.write_text(f"boundary {PROMPT_ROWS} prompt.ids\n", encoding="utf-8")
        started = time.monotonic()
        deadline = started + 180
        receipt = dict(schema="inkling2-mini-boundary-receipt/v1", reference=info, max_abs=args.max_abs,
                       max_rel_l2=args.max_rel_l2, status="FAIL", operators=[], logits={})
        try:
            for binary in operators:
                execute([str(binary)], args.out / f"{binary.name}.log", deadline)
                receipt["operators"].append(binary.name)
            log = args.out / "boundary.log"
            execute([str(verify), str(args.checkpoint.resolve()), "--qualification-boundary",
                     str(manifest.resolve()), str(args.out.resolve())], log, deadline)
            state = STATE_PASS.search(log.read_text(encoding="utf-8", errors="replace"))
            if not state:
                raise ValueError("missing bitwise rollover, restore and rollback witness")
            receipt["state"] = state[0]
            for arm in ARMS:
                receipt["logits"][arm] = list(compare(score_rows(args.out / f"{arm}.f32"), expected[arm],
                                                       args.max_abs, args.max_rel_l2))
            if not all(row["passed"] for rows in receipt["logits"].values() for row in rows):
                raise ValueError("independent logits or top-1 differ at a boundary position")
            if time.monotonic() > deadline:
                raise TimeoutError("180-second qualification budget expired")
            receipt["status"] = "PASS"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            receipt["error"] = str(error)
            raise
        finally:
            receipt["seconds"] = time.monotonic() - started
            (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"PASS Inkling 2 Mini HIP boundary gate ({receipt['seconds']:.1f} s)")
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"FAIL Inkling 2 Mini HIP boundary gate: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
