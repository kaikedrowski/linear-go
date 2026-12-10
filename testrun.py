"""Sanity sweep for the linear-Go solver.

Usage:
    python3 testrun.py                          # n=1..5, 10s each, basic=prune
    python3 testrun.py --n 6 --t 120            # deeper
    python3 testrun.py --csv out.csv            # write CSV (+ out_depths.csv)
    python3 testrun.py --cycle-rule draw        # override basic-ko convention
    python3 testrun.py --rule psk               # only one ko rule
    python3 testrun.py --no-tt                  # original search, no table
    python3 testrun.py --solve --n 7            # exact values (proofs), not estimates
    python3 testrun.py --solve --guess 0,0,3,4,0,1,2   # start each proof from a guess

Default mode is iterative deepening: a score per completed depth, exact
only once a depth is reached where no line is cut off. --solve instead
proves the exact value with narrow-window searches (MTD(f)) at a doubling
depth limit; a correct guess makes that two searches per depth.

Output is written as it happens, so a run that gets killed keeps
everything it finished:
  - an indented line is printed after each completed search depth
    (or, with --solve, after each search narrows the bounds), and an
    unindented line with the final result for each n;
  - with --csv, final results go to the CSV one row per n, and the
    indented lines go to <name>_depths.csv (<name>_bounds.csv with --solve).
"""

import argparse
import csv
import os
import sys
import time

from lineargo.engine import Board
from lineargo.solver import iterative_deepening, solve


FIELDS = ["n", "rule", "cycle_rule", "score", "completed_depth", "exact",
          "timed_out", "best_move", "nodes", "mean_branch", "max_branch", "time_s"]

SOLVE_FIELDS = ["n", "rule", "cycle_rule", "score", "lower", "upper", "exact",
                "timed_out", "depth_capped", "best_move", "nodes", "searches", "depth",
                "time_s"]


class RowWriter:
    """CSV writer that pushes every row to disk as soon as it is written."""

    def __init__(self, path, fields):
        self.path = path
        self.count = 0
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=fields)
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


def make_solve_row(n, rule, cycle_rule, r, dt):
    return dict(
        n=n,
        rule=rule,
        cycle_rule=cycle_rule if rule == "basic" else "-",
        score="" if r.score is None else r.score,
        lower=r.lower,
        upper=r.upper,
        exact=r.score is not None,
        timed_out=r.timed_out,
        depth_capped=r.depth_capped,
        best_move="-" if r.best_move is None else r.best_move,
        nodes=r.nodes,
        searches=r.searches,
        depth=r.depth,
        time_s=round(dt, 3),
    )


def run_solve(n, rule, time_limit_s, cycle_rule, guess, on_bound=None):
    """Prove one board's value. on_bound(row) is called after each search."""
    board = Board(n, rule)
    t0 = time.monotonic()

    on_search = None
    if on_bound is not None:
        def on_search(r):
            on_bound(make_solve_row(n, rule, cycle_rule, r, time.monotonic() - t0))

    r = solve(
        board, time_limit_s=time_limit_s, guess=guess,
        cycle_rule=cycle_rule if rule == "basic" else "prune",
        on_search=on_search,
    )
    return make_solve_row(n, rule, cycle_rule, r, time.monotonic() - t0)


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


def fmt_solve(row, final):
    if row["exact"]:
        flag, value = "exact", f"{row['score']:4d}"
    elif not final:
        flag, value = "", "   ?"
    else:
        flag = "CAPPED" if row["depth_capped"] else "TIMEOUT"
        value = "   ?"
    return (
        f"n={row['n']:2d} {row['rule']:5s} {row['cycle_rule']:5s} "
        f"value={value} {flag:7s} "
        f"bounds=[{row['lower']},{row['upper']}] "
        f"nodes={row['nodes']:>10d} searches={row['searches']} depth={row['depth']} "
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
    ap.add_argument("--solve", action="store_true",
                    help="prove exact values instead of iterative deepening")
    ap.add_argument("--guess", type=str, default="",
                    help="with --solve: comma-separated starting guesses for n=1,2,...")
    args = ap.parse_args()

    if args.solve and args.no_tt:
        ap.error("--solve always uses the transposition table")

    guesses = [int(g) for g in args.guess.split(",") if g.strip()]
    rules = ("basic", "psk") if args.rule == "both" else (args.rule,)
    fields = SOLVE_FIELDS if args.solve else FIELDS

    out = progress_out = None
    if args.csv:
        root, ext = os.path.splitext(args.csv)
        suffix = "_bounds" if args.solve else "_depths"
        out = RowWriter(args.csv, fields)
        progress_out = RowWriter(f"{root}{suffix}{ext or '.csv'}", fields)

    def on_progress(row):
        print("    " + (fmt_solve(row, final=False) if args.solve else fmt(row)), flush=True)
        if progress_out is not None:
            progress_out.write(row)

    try:
        for rule in rules:
            for n in range(1, args.n + 1):
                if args.solve:
                    guess = guesses[n - 1] if n <= len(guesses) else 0
                    row = run_solve(n, rule, args.t, args.cycle_rule, guess,
                                    on_bound=on_progress)
                    print(fmt_solve(row, final=True), flush=True)
                else:
                    row = run_one(n, rule, args.t, args.cycle_rule,
                                  on_depth=on_progress, use_tt=not args.no_tt)
                    print(fmt(row), flush=True)
                if out is not None:
                    out.write(row)
    finally:
        for w in (out, progress_out):
            if w is not None:
                w.close()

    if out is not None:
        print(f"\nwrote {out.path} ({out.count} rows)"
              f" and {progress_out.path} ({progress_out.count} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
