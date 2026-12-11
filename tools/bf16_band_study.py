#!/usr/bin/env python3
"""Bits per weight of the lossless banded BF16 rows (include/strix/weight/formats/bf16_exponent_band.hpp) on the
2-D BF16 tensors of safetensors files, without loading a model: per 32-block exponent span histogram and the exact
image size (196 bytes per 128 weights + 32 bytes per escape block), grouped as dense / head-embed / routed experts.

Usage: bf16_band_study.py FILE_OR_GLOB [...] [--sample N]   (--sample: at most N 32-blocks per tensor for the histogram;
       the image size is exact only without sampling)
Output: one JSON line per group: weights, span histogram (k = bits needed, 0..8), bits_per_weight (banded image),
        escape_blocks, and ideal_variable_bits (k chosen per block, the information bound of this family).
"""
import argparse, collections, glob, json, struct
import numpy as np

SUPER, BLOCK, SUPER_BYTES, ESCAPE_BYTES = 128, 32, 196, 32


def group_of(name):
    if 'expert' in name and 'shared' not in name:
        return 'experts'
    return 'head/embed' if ('embed' in name or 'lm_head' in name) else 'dense'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--sample', type=int, default=0)
    a = ap.parse_args()
    acc = collections.defaultdict(lambda: dict(weights=0, image_bytes=0, escapes=0, hist=np.zeros(9, np.int64)))
    for pattern in a.files:
        for f in sorted(glob.glob(pattern)):
            with open(f, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            mm = np.memmap(f, dtype=np.uint8, mode='r')
            for name, t in hdr.items():
                if name == '__metadata__' or t['dtype'] != 'BF16' or len(t['shape']) != 2:
                    continue
                rows, k = t['shape']
                if k % SUPER:
                    continue
                lo, hi = t['data_offsets']
                v = np.frombuffer(mm[8 + n + lo:8 + n + hi], dtype=np.uint16).reshape(-1, BLOCK)
                if a.sample and len(v) > a.sample:
                    v = v[np.linspace(0, len(v) - 1, a.sample).astype(np.int64)]
                e = ((v >> 7) & 0xFF).astype(np.int16)
                span = e.max(1) - e.min(1)
                need = np.zeros_like(span)
                for b in range(1, 9):
                    need[span >= (1 << (b - 1))] = b
                escape = (span > 15) | (e.min(1) == 255)
                g = acc[group_of(name)]
                scale = rows * k / (len(v) * BLOCK)
                g['weights'] += rows * k
                g['escapes'] += int(round(escape.sum() * scale))
                g['image_bytes'] += rows * (k // SUPER) * SUPER_BYTES + int(round(escape.sum() * scale)) * ESCAPE_BYTES
                g['hist'] += np.array([int((need == b).sum()) for b in range(9)])
    for name, g in acc.items():
        p = g['hist'] / max(1, g['hist'].sum())
        ideal = float(sum(p[b] * (8 + b + 12 / 32) for b in range(9)))
        print(json.dumps(dict(group=name, weights=g['weights'], span_bits_hist=g['hist'].tolist(),
                              bits_per_weight=round(g['image_bytes'] * 8 / max(1, g['weights']), 3),
                              escape_blocks=g['escapes'], ideal_variable_bits=round(ideal, 3))))


if __name__ == '__main__':
    main()
