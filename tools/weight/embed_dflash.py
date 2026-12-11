#!/usr/bin/env python3
"""Write a new one-file safetensors checkpoint with a DFlash drafter."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

PREFIX = "strix.dflash."
CONFIG_KEY = PREFIX + "config"
HEADER_LIMIT = 64 * 1024 * 1024
CONFIG_LIMIT = 64 * 1024


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def read_index(file):
    size = int.from_bytes(file.read(8), "little")
    if not 0 < size <= HEADER_LIMIT:
        raise ValueError(f"{file.name} has an invalid header length")
    header = file.read(size)
    if len(header) != size:
        raise ValueError(f"{file.name} has a truncated header")
    tensors = json.loads(header, object_pairs_hook=unique_object)
    if not isinstance(tensors, dict):
        raise ValueError(f"{file.name} has no tensor index")
    metadata = tensors.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"{file.name} has invalid metadata")
    end = 0
    ranges = []
    for entry in tensors.values():
        lo, hi = entry["data_offsets"]
        if type(lo) is not int or type(hi) is not int or hi < lo:
            raise ValueError(f"{file.name} has an invalid tensor range")
        ranges.append((lo, hi))
    for lo, hi in sorted(ranges):
        if lo != end:
            raise ValueError(f"{file.name} has overlapping or noncontiguous tensors")
        end = hi
    if os.fstat(file.fileno()).st_size != size + 8 + end:
        raise ValueError(f"{file.name} has an inconsistent payload length")
    return tensors, metadata, end


def embed(target_path, drafter_dir, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with (drafter_dir / "config.json").open("rb") as config_file:
        config = config_file.read(CONFIG_LIMIT + 1)
    if not 0 < len(config) <= CONFIG_LIMIT:
        raise ValueError("invalid DFlash config length")
    config_text = config.decode("utf-8")
    if not isinstance(json.loads(config_text, object_pairs_hook=unique_object), dict):
        raise ValueError("invalid DFlash config")

    with target_path.open("rb") as target, (drafter_dir / "model.safetensors").open("rb") as draft:
        target_tensors, metadata, target_size = read_index(target)
        draft_tensors, _, draft_size = read_index(draft)
        if not draft_tensors or any(name.startswith(PREFIX) for name in target_tensors) or CONFIG_KEY in metadata:
            raise ValueError("empty DFlash tensors or reserved namespace already present")
        for name, tensor in draft_tensors.items():
            first, last = tensor["data_offsets"]
            target_tensors[PREFIX + name] = {
                **tensor, "data_offsets": [target_size + first, target_size + last]
            }
        metadata[CONFIG_KEY] = config_text
        header = json.dumps({"__metadata__": metadata, **target_tensors}, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        if len(header) > HEADER_LIMIT:
            raise ValueError("combined header exceeds the reader limit")

        pending = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
        temp_path = Path(pending.name)
        try:
            with pending:
                pending.write(len(header).to_bytes(8, "little"))
                pending.write(header)
                shutil.copyfileobj(target, pending, 8 * 1024 * 1024)
                shutil.copyfileobj(draft, pending, 8 * 1024 * 1024)
                if pending.tell() != len(header) + 8 + target_size + draft_size:
                    raise OSError("an input changed length while copying")
            os.link(temp_path, output)  # publish the completed image without replacing an existing file
        finally:
            temp_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("drafter_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        embed(args.target, args.drafter_directory, args.output)
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
