#!/usr/bin/env python3
"""Build pinned plain-text documents and fixed-length manifests for gate v2."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

BANDS = (16384, 32768, 65536)
MIN_ROWS = 800  # gate_v2 LIMITS["min_rows"]
MIN_DOCUMENTS = 3  # frozen reference NLL needs three independent documents per class
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_spec(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec["schema"] != "strix-long-heldout/v1":
        raise ValueError("invalid long held-out source schema")
    seen = set()
    for doc in spec["documents"]:
        name = doc["id"]
        if not NAME.fullmatch(name) or name in seen or not NAME.fullmatch(doc["class"]):
            raise ValueError(f"{name}: invalid or duplicate document ID or content class")
        if not doc["sources"]:
            raise ValueError(f"{name}: empty source list")
        seen.add(name)
    counts = Counter(doc["class"] for doc in spec["documents"])
    if not counts or min(counts.values()) < MIN_DOCUMENTS:
        raise ValueError("each content class needs at least three independent documents")
    return spec["documents"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def build_docs(spec, root, out):
    root = root.resolve()
    documents = {}
    seen = set()
    for doc in load_spec(spec):
        parts = []
        for source in doc["sources"]:
            path = (root / source["path"]).resolve()
            if not path.is_relative_to(root) or Path(source["path"]).is_absolute():
                raise ValueError(f"{source['path']}: source outside corpus root")
            raw = path.read_bytes()
            text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
            raw_sha, text_sha = sha(raw), sha(text.encode("utf-8"))
            if raw_sha != source["sha256"] or text_sha in seen:
                raise ValueError(f"{source['path']}: source hash changed or text reused")
            if not text.strip() or re.search(r"[\x00-\x08\x0b-\x1f\x7f]", text):
                raise ValueError(f"{source['path']}: empty source or control characters")
            seen.add(text_sha)
            parts.append(text)
        documents[doc["id"]] = ("\n\n".join(parts) + "\n").encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    for name, text in documents.items():
        (out / f"{name}.txt").write_bytes(text)
    write_json(out / "documents.json", {"spec_sha256": sha(spec.read_bytes()),
                                        "documents": {name: sha(text) for name, text in documents.items()}})


def read_ids(path):
    fields = re.split(r"[,\s]+", path.read_text(encoding="utf-8").strip())
    if not all(x.isascii() and x.isdecimal() for x in fields):
        raise ValueError(f"{path}: expected comma/whitespace-separated decimal token IDs")
    ids = list(map(int, fields))
    if max(ids) >= 2**32:
        raise ValueError(f"{path}: token ID outside uint32")
    return ids


def ids_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def cut(spec, ids_dir, out, head_rows):
    if not 2 <= head_rows <= min(BANDS):
        raise ValueError("invalid head row count")
    docs = load_spec(spec)
    counts = Counter(doc["class"] for doc in docs)
    scored = head_rows - 1
    siblings = {cls: (MIN_ROWS + n * scored - 1) // (n * scored) for cls, n in counts.items()}
    # The last head row has no next token. Move the window start by one scored run,
    # keeping exactly N input tokens and disjoint label positions for every sibling.
    outputs = {tokens: {} for tokens in BANDS}
    labels_seen = set()
    for doc in docs:
        name, cls = doc["id"], doc["class"]
        ids = read_ids(ids_dir / f"{name}.ids")
        spans = range(siblings[cls])
        needed = max(BANDS) + spans[-1] * scored
        if len(ids) < needed:
            raise ValueError(f"{name}: {len(ids)} tokens, need {needed} from this tokenizer")
        for tokens in BANDS:
            for i in spans:
                start, end = i * scored, i * scored + tokens
                label_start = end - scored
                label_sha = ids_sha(ids[label_start:end])
                if label_sha in labels_seen:
                    raise ValueError(f"{name}: repeated scored token sequence")
                labels_seen.add(label_sha)
                case = f"{name}-{tokens}-{i + 1}"
                window = ids[start:end]
                outputs[tokens][case] = (window, {"document": name, "class": cls, "start": start,
                    "end": end, "label_start": label_start, "labels_sha256": label_sha,
                    "ids_sha256": ids_sha(window)})
    for tokens, cases in outputs.items():
        band = out / f"b{tokens // 1024}"
        band.mkdir(parents=True, exist_ok=True)
        manifest, windows, classes, documents = [], {}, {}, {}
        for case, (ids, meta) in cases.items():
            name = f"{case}.ids"
            (band / name).write_text(" ".join(map(str, ids)) + "\n", encoding="ascii", newline="\n")
            manifest.append(f"{case}\t{tokens}\t{name}\n")
            windows[case], classes[case], documents[case] = meta, meta["class"], meta["document"]
        (band / "windows.tsv").write_text("".join(manifest), encoding="ascii", newline="\n")
        write_json(band / "classes.json", classes)
        write_json(band / "documents.json", documents)
        write_json(band / "provenance.json", {"spec_sha256": sha(spec.read_bytes()), "tokens": tokens,
            "head_rows": head_rows, "scored_rows_per_class": {
                cls: n * scored for cls, n in Counter(classes.values()).items()}, "windows": windows})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    docs = sub.add_parser("docs")
    docs.add_argument("--root", type=Path, required=True)
    windows = sub.add_parser("cut")
    windows.add_argument("--ids", type=Path, required=True)
    windows.add_argument("--head-rows", type=int, default=256)
    for command in (docs, windows):
        command.add_argument("--spec", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "docs":
            build_docs(args.spec, args.root, args.out)
        else:
            cut(args.spec, args.ids, args.out, args.head_rows)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
