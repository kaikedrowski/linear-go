"""Sanity sweep for the linear-Go solver.

Usage:
    python3 testrun.py                 # quick sanity: n = 1..5, 10s each
    python3 testrun.py --n 6 --t 30    # custom max n and per-board time
    python3 testrun.py --csv out.csv   # write full CSV, n = 1..10, 60s each

Exact values match the minimax value of the resolved game tree; timed-out
rows give the score at the deepest completed depth (a bounded lookahead
value, not a proof).
"""

import argparse
import csv
import sys
import time
from collections import defaultdict

from lineargo.engine import Board
from lineargo.solver import iterative_deepening


FIELDS = ["n", "rule", "score", "completed_depth", "exact", "timed_out",
          "best_move", "nodes", "mean_branch", "max_branch", "time_s"]


def run_one(n: int, rule: str, time_limit_s: float) -> dict:
    board = Board(n, rule)
    t0 = time.monotonic()
    r = iterative_deepening(board, time_limit_s=time_limit_s)
    dt = time.monotonic() - t0

    per_depth: dict[int, list[int]] = defaultdict(list)
    for d, width in r.branching:
        per_depth[d].append(width)

    if per_depth:
        mean_branch = round(
            sum(sum(v) / len(v) for v in per_depth.values()) / len(per_depth), 2
        )
        max_branch = max(max(v) for v in per_depth.values())
    else:
        mean_branch = max_branch = 0

    exact = r.max_depth_reached < r.completed_depth
    return dict(
        n=n,
        rule=rule,
        score=r.score,
        completed_depth=r.completed_depth,
        exact=exact,
        timed_out=r.timed_out,
        best_move=r.best_move,
        nodes=r.nodes,
        mean_branch=mean_branch,
        max_branch=max_branch,
        time_s=round(dt, 3),
    )


def fmt(row: dict) -> str:
    flag = "TIMEOUT" if row["timed_out"] else ("exact" if row["exact"] else "bounded")
    return (
        f"n={row['n']:2d} {row['rule']:5s} "
        f"score={row['score']:4d} "
        f"depth={row['completed_depth']:2d} {flag:7s} "
        f"nodes={row['nodes']:>10d} "
        f"branch(mean/max)={row['mean_branch']}/{row['max_branch']} "
        f"{row['time_s']:6.2f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="max board size (default 5)")
    ap.add_argument("--t", type=float, default=10.0, help="seconds per board (default 10)")
    ap.add_argument("--csv", type=str, default=None, help="write results to CSV")
    args = ap.parse_args()

    rows = []
    for rule in ("basic", "psk"):
        for n in range(1, args.n + 1):
            row = run_one(n, rule, args.t)
            rows.append(row)
            print(fmt(row), flush=True)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv} ({len(rows)} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())