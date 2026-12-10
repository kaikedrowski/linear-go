"""Sanity sweep for the linear-Go solver.

Usage:
    python3 testrun.py                          # n=1..5, 10s each, basic=prune
    python3 testrun.py --n 6 --t 120            # deeper
    python3 testrun.py --csv out.csv            # write CSV (+ out_depths.csv)
    python3 testrun.py --cycle-rule draw        # override basic-ko convention
    python3 testrun.py --rule psk               # only one ko rule
    python3 testrun.py --no-tt                  # original search, no table

Output is written as it happens, so a run that gets killed keeps
everything it finished:
  - an indented line is printed after each completed search depth,
    and an unindented line with the final result for each n;
  - with --csv, final results go to the CSV one row per n, and each
    completed depth goes to <name>_depths.csv.
"""

import argparse
import csv
import os
import sys
import time

from lineargo.engine import Board
from lineargo.solver import iterative_deepening


FIELDS = ["n", "rule", "cycle_rule", "score", "completed_depth", "exact",
          "timed_out", "best_move", "nodes", "mean_branch", "max_branch", "time_s"]


class RowWriter:
    """CSV writer that pushes every row to disk as soon as it is written."""

    def __init__(self, path):
        self.path = path
        self.count = 0
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()
        self._sync()

    def write(self, row):
        self._w.writerow(row)
        self._sync()
        self.count += 1

    def _sync(self):
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self):
        self._f.close()


def branch_stats(branching):
    """Mean over depths of the per-depth mean width, and the max width.

    branching maps depth -> [positions expanded, total moves, max moves].
    """
    if not branching:
        return 0, 0

    per_depth = [total / count for count, total, _ in branching.values()]
    mean_branch = round(sum(per_depth) / len(per_depth), 2)
    max_branch = max(m for _, _, m in branching.values())
    return mean_branch, max_branch


def make_row(n, rule, cycle_rule, r, dt):
    mean_branch, max_branch = branch_stats(r.branching)
    return dict(
        n=n,
        rule=rule,
        cycle_rule=cycle_rule if rule == "basic" else "-",
        score=r.score,
        completed_depth=r.completed_depth,
        exact=not r.depth_limited,
        timed_out=r.timed_out,
        best_move=r.best_move,
        nodes=r.nodes,
        mean_branch=mean_branch,
        max_branch=max_branch,
        time_s=round(dt, 3),
    )


def run_one(n, rule, time_limit_s, cycle_rule, on_depth=None, use_tt=True):
    """Solve one board. on_depth(row) is called after each completed depth."""
    board = Board(n, rule)
    t0 = time.monotonic()

    on_iteration = None
    if on_depth is not None:
        def on_iteration(r):
            on_depth(make_row(n, rule, cycle_rule, r, time.monotonic() - t0))

    kwargs = {"cycle_rule": cycle_rule} if rule == "basic" else {}
    r = iterative_deepening(
        board, time_limit_s=time_limit_s, on_iteration=on_iteration,
        use_tt=use_tt, **kwargs
    )
    dt = time.monotonic() - t0

    return make_row(n, rule, cycle_rule, r, dt)


def fmt(row):
    flag = "TIMEOUT" if row["timed_out"] else ("exact" if row["exact"] else "bounded")
    return (
        f"n={row['n']:2d} {row['rule']:5s} {row['cycle_rule']:5s} "
        f"score={row['score']:4d} "
        f"depth={row['completed_depth']:2d} {flag:7s} "
        f"nodes={row['nodes']:>10d} "
        f"branch={row['mean_branch']}/{row['max_branch']} "
        f"{row['time_s']:6.2f}s"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--t", type=float, default=10.0)
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--cycle-rule", type=str, default="prune",
                    choices=["prune", "draw"])
    ap.add_argument("--rule", type=str, default="both",
                    choices=["basic", "psk", "both"])
    ap.add_argument("--no-tt", action="store_true",
                    help="use the original search without the transposition table")
    args = ap.parse_args()

    rules = ("basic", "psk") if args.rule == "both" else (args.rule,)

    out = depth_out = None
    if args.csv:
        root, ext = os.path.splitext(args.csv)
        out = RowWriter(args.csv)
        depth_out = RowWriter(f"{root}_depths{ext or '.csv'}")

    def on_depth(row):
        print("    " + fmt(row), flush=True)
        if depth_out is not None:
            depth_out.write(row)

    try:
        for rule in rules:
            for n in range(1, args.n + 1):
                row = run_one(n, rule, args.t, args.cycle_rule,
                              on_depth=on_depth, use_tt=not args.no_tt)
                print(fmt(row), flush=True)
                if out is not None:
                    out.write(row)
    finally:
        for w in (out, depth_out):
            if w is not None:
                w.close()

    if out is not None:
        print(f"\nwrote {out.path} ({out.count} rows)"
              f" and {depth_out.path} ({depth_out.count} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
