#!/usr/bin/env python3
"""Write one JSON record per served request, sorted by numeric request ID."""

import argparse
import json
from pathlib import Path
import re


PREFIX = "strix-serve-request/v1 "


def collect(log, output):
    log, output = Path(log), Path(output)
    output.unlink(missing_ok=True)
    records = {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if not line.startswith(PREFIX):
                continue
            try:
                record = json.loads(line[len(PREFIX):])
                request_id = record["request_id"]
                ids = record["generated_ids"]
                if (not line.endswith("\n") or type(request_id) is not int or request_id < 0
                        or request_id in records
                        or record["finish"] not in ("length", "stop", "context", "cancelled", "error")
                        or not isinstance(ids, list)
                        or any(type(token) is not int or not 0 <= token <= 0xffffffff for token in ids)
                        or not re.fullmatch(r"[0-9a-f]{16}", record["ids_digest"])):
                    raise ValueError("invalid or duplicate request receipt")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{log}:{number}: {error}") from error
            records[request_id] = record
    if records:
        with output.open("w", encoding="utf-8", newline="\n") as stream:
            for request_id in sorted(records):
                stream.write(json.dumps(records[request_id], sort_keys=True, separators=(",", ":")) + "\n")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log")
    parser.add_argument("output")
    args = parser.parse_args()
    try:
        if not collect(args.log, args.output):
            parser.exit(2, f"{args.log}: no per-request ID receipts\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
