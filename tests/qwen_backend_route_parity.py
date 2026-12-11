#!/usr/bin/env python3
"""Compare normalized Qwen CLI/HTTP native receipts captured on HIP and CUDA."""

import argparse
import copy
import json
from pathlib import Path
import re
import sys


REQUIRED_MODELS = {"qwen3.8-flash-next", "qwen4-35b-a3b"}
REQUIRED_BACKENDS = {"hip", "cuda"}
REQUIRED_ENTRY_POINTS = {"cli", "http"}
REQUIRED_STATE = {"attention_kv", "sparse_index", "recurrent_matrix",
                  "convolution_history", "ngram_history"}
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


def require(condition, scope, message):
    if not condition:
        raise ValueError(f"{scope}: {message}")


def digest(value):
    return isinstance(value, str) and HEX_DIGEST.fullmatch(value) is not None


def token_id(value):
    return type(value) is int and value >= 0


def validate(record, scope):
    require(digest(record["pack_sha256"]), scope, "NO-REFERENCE pack digest")
    require(digest(record["prompt_sha256"]), scope, "NO-REFERENCE prompt digest")
    request = record["request"]
    require(request["profile"] in ("exact", "fast", "turbo"), scope, "invalid profile")
    require(type(request["generate"]) is int and request["generate"] > 0, scope, "invalid generation count")
    ids = record["token_ids"]
    require(isinstance(ids, list) and len(ids) == request["generate"] and all(map(token_id, ids)),
            scope, "NO-REFERENCE complete emitted token IDs")
    route = record["route"]
    require(route["draft"] in ("none", "mtp"), scope, "NO-REFERENCE executed drafter")
    require(isinstance(route["kv"], str) and bool(route["kv"]), scope, "NO-REFERENCE executed KV format")
    require(type(route["context"]) is int and route["context"] > 0, scope, "NO-REFERENCE context capacity")
    state = record["state"]
    require(type(state["position"]) is int and state["position"] > 0, scope, "NO-REFERENCE committed frontier")
    components = state["components"]
    require(REQUIRED_STATE <= components.keys() and all(map(digest, components.values())),
            scope, "NO-REFERENCE canonical target state digests")
    logits = record["logits"]
    require(bool(logits) and all(pos.isascii() and pos.isdecimal() and digest(value)
                                for pos, value in logits.items()), scope, "NO-REFERENCE aligned full-logit digests")
    return record


def compare(document, cross_backend_bytes=False):
    """Compare native evidence. CUDA and HIP must agree on logical route and tokens."""
    require(document.keys() == REQUIRED_MODELS, "models", "both described models are required")
    for model, backends in document.items():
        require(backends.keys() == REQUIRED_BACKENDS, model, "HIP and CUDA are required")
        witnesses = {}
        for backend, records in backends.items():
            scope = f"{model}/{backend}"
            require(records.keys() == REQUIRED_ENTRY_POINTS, scope, "CLI and HTTP are required")
            cli = validate(records["cli"], f"{scope}/cli")
            http = validate(records["http"], f"{scope}/http")
            for key in ("pack_sha256", "prompt_sha256", "request", "route", "token_ids", "logits", "state"):
                require(cli[key] == http[key], scope, f"MISMATCH CLI/HTTP {key}")
            witnesses[backend] = cli
        hip, cuda = witnesses["hip"], witnesses["cuda"]
        keys = ("pack_sha256", "prompt_sha256", "request", "route", "token_ids")
        if cross_backend_bytes:
            keys += ("logits", "state")
        for key in keys:
            require(hip[key] == cuda[key], model, f"MISMATCH HIP/CUDA {key}")
        require(hip["logits"].keys() == cuda["logits"].keys() and hip["state"]["position"] == cuda["state"]["position"],
                model, "MISMATCH HIP/CUDA witness frontiers")


def self_test():
    zero = "0" * 64
    one = "1" * 64
    fixture = {
        "pack_sha256": zero, "prompt_sha256": one,
        "request": {"profile": "exact", "generate": 2, "temperature": 0},
        "route": {"draft": "none", "context": 8192, "kv": "bf16"},
        "token_ids": [15, 16], "logits": {"12": zero, "13": one},
        "state": {"position": 14, "components": dict.fromkeys(REQUIRED_STATE, zero)},
    }
    evidence = {m: {b: {r: copy.deepcopy(fixture) for r in REQUIRED_ENTRY_POINTS} for b in REQUIRED_BACKENDS}
                for m in REQUIRED_MODELS}
    compare(evidence, cross_backend_bytes=True)
    for field in ("token_ids", "logits", "state", "route"):
        altered = copy.deepcopy(evidence)
        victim = altered["qwen4-35b-a3b"]["hip"]["http"]
        if field == "token_ids":
            victim[field][0] += 1
        elif field == "logits":
            victim[field]["12"] = one
        elif field == "state":
            victim[field]["components"]["attention_kv"] = one
        else:
            victim[field]["draft"] = "mtp"
        try:
            compare(altered)
        except ValueError as exc:
            require(f"MISMATCH CLI/HTTP {field}" in str(exc), "self-test", str(exc))
        else:
            raise ValueError(f"self-test accepted damaged {field}")

    altered = copy.deepcopy(evidence)
    for record in altered["qwen3.8-flash-next"]["cuda"].values():
        record["route"]["draft"] = "mtp"
    try:
        compare(altered)
    except ValueError as exc:
        require("MISMATCH HIP/CUDA route" in str(exc), "self-test", str(exc))
    else:
        raise ValueError("self-test accepted a cross-backend route mismatch")
    print("qwen_backend_route_parity: synthetic positive and negative checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evidence", type=Path)
    source.add_argument("--self-test", action="store_true")
    parser.add_argument("--cross-backend-bytes", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
        else:
            compare(json.loads(args.evidence.read_text(encoding="utf-8")), args.cross_backend_bytes)
            print("PASS Qwen CLI/HTTP tokens, full logits and target state on each backend, and HIP/CUDA route parity")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"qwen_backend_route_parity: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
