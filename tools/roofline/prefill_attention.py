#!/usr/bin/env python3
"""Count useful QK and PV FLOPs for causal prompt attention."""

import argparse
import json


def causal_pairs(rows, prefix=0, window=None):
    """Count visible query/key pairs for one visit, including each query's key."""
    if rows < 1 or prefix < 0 or (window is not None and window < 1):
        raise ValueError("rows and window must be positive and prefix must be nonnegative")
    first = prefix + 1
    if window is None:
        return rows * (2 * first + rows - 1) // 2
    growing = min(rows, max(0, window - first))
    return growing * (2 * first + growing - 1) // 2 + (rows - growing) * window


def attention_flops(rows, *, query_heads, head_width, full_visits, sliding_visits,
                    prefix=0, window=None):
    if query_heads < 1 or head_width < 1:
        raise ValueError("query heads and head width must be positive")
    if min(full_visits, sliding_visits) < 0 or full_visits + sliding_visits == 0:
        raise ValueError("visit counts must be nonnegative with at least one visit")
    if sliding_visits and window is None:
        raise ValueError("sliding visits require a window")

    full_pairs = causal_pairs(rows, prefix) * full_visits
    sliding_pairs = causal_pairs(rows, prefix, window) * sliding_visits if window is not None else 0
    # One dot product and one value accumulation per pair and query head.
    flops_per_pair = 2 * 2 * query_heads * head_width
    return {"rows": rows, "full_flops": flops_per_pair * full_pairs,
            "sliding_flops": flops_per_pair * sliding_pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True, help="new prompt tokens")
    parser.add_argument("--prefix", type=int, default=0, help="previously computed tokens")
    parser.add_argument("--window", type=int, help="maximum visible keys including the query token")
    parser.add_argument("--query-heads", type=int, required=True)
    parser.add_argument("--head-width", type=int, required=True, help="common query, key and value width")
    parser.add_argument("--full-visits", type=int, default=0)
    parser.add_argument("--sliding-visits", type=int, default=0)
    try:
        result = attention_flops(**vars(parser.parse_args()))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
