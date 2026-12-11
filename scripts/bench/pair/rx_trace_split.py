#!/usr/bin/env python3
"""Per-step split of a two-rank TP decode from the shared exchange channel's RX trace (<ENV>RX_TRACE) of both ranks.

Usage: rx_trace_split.py RUN_DIR LABEL [LABEL ...]
  Run each arm with <ENV>RX_TRACE=RUN_DIR/LABEL.rx on both ranks (STRIX_GLMX_ for GLM-5.3, STRIX_MMX_ for MiniMax M3.1;
  the channel writes LABEL.rx.<rank> when it is destroyed) and copy rank 1's file next to rank 0's.

Line format per exchange (one file per rank, <label>.rx.<rank>): sequence kind bytes tx_seen_ns wire_done_ns rx_published_ns
  tx_seen   = the progress thread saw the producer's TX flag (GPU partial ready; the GPU now spins on the RX flag)
  wire_done = the transport exchange returned (own frame sent, peer frame received)
  published = RX flag released to the consumer kernel
Per step (steps end at a kind-3 argmax exchange) and per rank:
  wire  = sum(wire_done - tx_seen)   : link latency + waiting for the later peer (imbalance)
  check = sum(published - wire_done) : trailer / CRC / flag
  gap   = step wall - wire - check   : GPU compute between exchanges (+ flag poll + launch gaps)
Pair: per exchange floor = min(wire r0, wire r1) (the later rank only waits for the link), skew = |wire r0 - wire r1|.
Steps are grouped by the step's attention-sum bytes (= rows x row bytes), so one file with several batch sizes splits.
"""
import os
import statistics as st
import sys
from collections import OrderedDict


def load(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 6:
                rows.append(tuple(int(x) for x in p))
    return rows


def steps_of(rows):
    out, cur = [], []
    for r in rows:
        cur.append(r)
        if r[1] == 3:
            out.append(cur)
            cur = []
    return out


def med(v):
    return st.median(v) if v else float('nan')


def analyse(d, lab):
    r0, r1 = load(os.path.join(d, lab + '.rx.0')), load(os.path.join(d, lab + '.rx.1'))
    if not r0:
        print(f'{lab}: no RX trace (rank 0)')
        return
    peer = {r[0]: r for r in r1}
    s0 = steps_of(r0)
    groups = OrderedDict()
    prev_end = None
    for s in s0:
        end = s[-1][5]
        if prev_end is not None:
            sums = [m for m in s if m[1] in (1, 2)]
            if sums:
                key = (sums[0][2], len(s))
                groups.setdefault(key, []).append((prev_end, s))
        prev_end = end
    print(f'== {lab}: rank0 exchanges {len(r0)} rank1 {len(r1)} steps {len(s0)}')
    for (b, n), items in groups.items():
        if len(items) < 4:
            continue
        items = items[2:]  # drop the first steps of each group (graph capture / warm-up)
        wall, wire, chk, gap, floor, skew, wire1 = [], [], [], [], [], [], []
        for start, s in items:
            w = sum(m[4] - m[3] for m in s)
            c = sum(m[5] - m[4] for m in s)
            t = s[-1][5] - start
            wall.append(t / 1e6); wire.append(w / 1e6); chk.append(c / 1e6); gap.append((t - w - c) / 1e6)
            fl = sk = w1 = 0
            for m in s:
                q = peer.get(m[0])
                if q is None:
                    continue
                a, bb = m[4] - m[3], q[4] - q[3]
                fl += min(a, bb); sk += abs(a - bb); w1 += bb
            floor.append(fl / 1e6); skew.append(sk / 1e6); wire1.append(w1 / 1e6)
        sums = sum(1 for m in items[0][1] if m[1] in (1, 2))
        per_msg = [m[4] - m[3] for _, s in items for m in s if m[1] in (1, 2)]
        print(f'  group bytes/sum-msg {b} msgs/step {n} (sums {sums}) steps {len(items)}: wall med {med(wall):.3f} ms '
              f'({1000.0 / med(wall):.2f} steps/s) | r0 wire {med(wire):.3f} check {med(chk):.3f} gap(compute) {med(gap):.3f} | '
              f'r1 wire {med(wire1):.3f} | pair floor {med(floor):.3f} skew {med(skew):.3f} ms/step')
        if per_msg:
            per_msg.sort()
            k = len(per_msg)
            print(f'    r0 per sum-msg wire us p10 {per_msg[k // 10] / 1e3:.1f} p50 {per_msg[k // 2] / 1e3:.1f} '
                  f'p90 {per_msg[9 * k // 10] / 1e3:.1f}; exposed share (r0 wire+check)/wall {100 * (med(wire) + med(chk)) / med(wall):.1f} %')


def main():
    d = sys.argv[1]
    for lab in sys.argv[2:]:
        try:
            analyse(d, lab)
        except Exception as e:  # never fail the ticket summary
            print(f'{lab}: analysis error {e!r}')


if __name__ == '__main__':
    main()
