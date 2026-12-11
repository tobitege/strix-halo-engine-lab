#!/usr/bin/env python3
"""Qwen4 tokenizer from the official release files (tiktoken.model + tokenizer_config.json) -> GGUF tokenizer arrays.

The release ships no tokenizer.json: the vocabulary is a tiktoken rank file (base64 bytes, rank) and the specials are
the added_tokens_decoder of tokenizer_config.json. This module derives the byte-level GPT-2 view our BPE tokenizer
reads (tokens, token types, merges) and the pre-tokenizer name. Stdlib only.

Merges: one per multi-byte token, in token rank order. A token of rank r is the merge of the two pieces byte-pair
encoding over ranks < r yields for its bytes; when that leaves more than two pieces, the merge is the last step of
encoding with the whole base vocabulary stopped at two pieces; a token with neither has no merge. This reproduces the
merge list of the published Qwen3.5/3.8 tokenizer exactly (checked against it: same 247587 merges, same order).
"""
import base64
import json
import os

# The release's pretokenize_regex. Our "qwen35" word_runs rule implements exactly these alternatives (the (?i:...)
# contraction group is the case-folded spelling of the enumerated qwen35 contractions); "qwen4" is its GGUF name.
QWEN4_PRETOKENIZE_REGEX = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
                           "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
PRE_NAME = "qwen4"
RESERVED_SPECIALS = 276  # tokenization_qwen4.py: base tokens + 276 special/reserved slots = vocab_size

# GGUF token types
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5


def byte_unicode():
    """GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to U+0100.."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_ranks(path):
    ranks = {}
    with open(path, "rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tok, rank = line.split()
            b = base64.b64decode(tok)
            r = int(rank)
            if b in ranks:
                raise ValueError(f"{path}: duplicate token for rank {r}")
            ranks[b] = r
    if sorted(ranks.values()) != list(range(len(ranks))):
        raise ValueError(f"{path}: ranks are not 0..{len(ranks) - 1}")
    return ranks


def bpe_parts(ranks, token, max_rank, stop):
    """Byte-pair encodes `token` with ranks < max_rank, lowest rank first, until `stop` pieces remain or none merge."""
    parts = [bytes([b]) for b in token]
    while len(parts) > stop:
        best, best_i = None, None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < max_rank and (best is None or r < best):
                best, best_i = r, i
        if best is None:
            break
        parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
    return parts


def build(hf_dir):
    """Returns dict(tokens, token_type, merges, pre, eos, pad, bos, specials) for the GGUF tokenizer.ggml.* keys."""
    ranks = load_ranks(os.path.join(hf_dir, "tiktoken.model"))
    cfg = json.load(open(os.path.join(hf_dir, "tokenizer_config.json"), encoding="utf-8"))
    hf = json.load(open(os.path.join(hf_dir, "config.json"), encoding="utf-8"))
    tc = hf.get("text_config", hf)
    vocab = int(tc["vocab_size"])
    n_base = len(ranks)
    if n_base + RESERVED_SPECIALS != vocab:
        raise ValueError(f"tiktoken {n_base} + {RESERVED_SPECIALS} reserved != vocab_size {vocab}")
    bu = byte_unicode()
    by_rank = [None] * n_base
    for b, r in ranks.items():
        by_rank[r] = b
    tokens = ["".join(bu[x] for x in b) for b in by_rank]
    ttype = [NORMAL] * n_base
    merges = []
    for r, b in enumerate(by_rank):
        if len(b) < 2:
            continue
        parts = bpe_parts(ranks, b, r, 1)
        if len(parts) != 2:
            # Not one merge of lower ranks: the merge is the last step of encoding the bytes with the whole base
            # vocabulary, stopped at two pieces (a piece may rank above the token).
            parts = bpe_parts(ranks, b, n_base, 2)
            if len(parts) != 2:
                continue
        merges.append("".join(bu[x] for x in parts[0]) + " " + "".join(bu[x] for x in parts[1]))
    specials = {int(k): v["content"] for k, v in cfg.get("added_tokens_decoder", {}).items()}
    for i in range(n_base, vocab):
        if i in specials:
            tokens.append(specials[i])
            # special -> control; a non-special added token (the six fim/repo tokens) stays matchable in plain text as
            # in the release tokenizer -> user-defined (the published third-party GGUF types them control).
            ttype.append(CONTROL if cfg["added_tokens_decoder"][str(i)].get("special", True) else USER_DEFINED)
        else:
            tokens.append(f"[PAD{i}]")  # unused slot, named as tools/qwen35/convert.py names them
            ttype.append(UNUSED)
    if any(i < n_base for i in specials):
        raise ValueError("an added token overlaps the base vocabulary")
    lookup = {t: i for i, t in enumerate(tokens)}

    def tid(name):
        v = cfg.get(name)
        if isinstance(v, dict):
            v = v.get("content")
        return lookup.get(v) if v is not None else None

    eos = tid("eos_token")
    pad = tid("pad_token")
    regex = cfg.get("pretokenize_regex")
    if regex is not None and regex != QWEN4_PRETOKENIZE_REGEX:
        raise ValueError("tokenizer_config pretokenize_regex differs from the qwen4 rule")
    return {"tokens": tokens, "token_type": ttype, "merges": merges, "pre": PRE_NAME, "eos": eos, "pad": pad,
            "bos": tid("bos_token"), "n_base": n_base, "vocab": vocab,
            "chat_template": _chat_template(hf_dir, cfg)}


def _chat_template(hf_dir, cfg):
    if cfg.get("chat_template"):
        return cfg["chat_template"]
    p = os.path.join(hf_dir, "tokenizer-compat", "chat_template.jinja")
    return open(p, encoding="utf-8").read() if os.path.exists(p) else None
