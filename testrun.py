"""Benchmark 1 x n Go under basic ko and/or positional superko.

Examples:
    # Fast exact basic-ko graph solve, including 1x5:
    python3 testrun.py --rule basic --n 6 --t 30

    # Your path-local same-turn pruning convention:
    python3 testrun.py --rule basic --n 5 --t 30 --cycle-rule prune

    # PSK search:
    python3 testrun.py --rule psk --n 5 --t 30

    # Full sweep, CSV, and progress heartbeats:
    python3 testrun.py --n 6 --t 30 --csv sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from lineargo.engine import Board
from lineargo.solver import iterative_deepening

FIELDS = [
    "n", "rule", "cycle_rule", "method", "score", "completed_depth",
    "exact", "timed_out", "best_move", "nodes", "graph_edges",
    "mean_branch", "max_branch", "tt_hits", "tt_stores", "tt_cutoffs",
    "tt_size", "time_s",
]


def run_one(
    n: int,
    rule: str,
    seconds: float,
    cycle_rule: str,
    use_tt: bool,
    progress_interval_s: float,
) -> dict:
    board = Board(n, rule)
    started = time.monotonic()

    def report_progress(requested: int, nodes: int, extra: int) -> None:
        elapsed = time.monotonic() - started
        if requested == 0:
            message = f"graph states={nodes:,} frontier={extra:,}"
        else:
            message = (
                f"iteration_depth={requested} deepest={extra} "
                f"total_nodes={nodes:,}"
            )
        print(
            f"  progress n={n} {rule}: {message} elapsed={elapsed:.1f}s",
            flush=True,
        )

    result = iterative_deepening(
        board,
        time_limit_s=seconds,
        cycle_rule=cycle_rule if rule == "basic" else "prune",
        use_tt=use_tt,
        on_progress=report_progress if progress_interval_s > 0 else None,
        progress_interval_s=progress_interval_s,
    )
    elapsed = time.monotonic() - started

    return {
        "n": n,
        "rule": rule,
        "cycle_rule": cycle_rule if rule == "basic" else "-",
        "method": result.method,
        "score": result.score,
        "completed_depth": result.completed_depth,
        "exact": result.exact,
        "timed_out": result.timed_out,
        "best_move": result.best_move,
        "nodes": result.nodes,
        "graph_edges": result.graph_edges,
        "mean_branch": round(result.mean_branch, 3),
        "max_branch": result.max_branch,
        "tt_hits": result.tt_hits,
        "tt_stores": result.tt_stores,
        "tt_cutoffs": result.tt_cutoffs,
        "tt_size": result.tt_size,
        "time_s": round(elapsed, 3),
    }


def format_row(row: dict) -> str:
    if row["timed_out"]:
        status = "TIMEOUT"
    elif row["exact"]:
        status = "exact"
    else:
        status = "bounded"
    return (
        f"n={row['n']:2d} {row['rule']:5s} {row['cycle_rule']:5s} "
        f"score={row['score']:4d} depth={row['completed_depth']:3d} "
        f"{status:7s} nodes={row['nodes']:>10,d} "
        f"edges={row['graph_edges']:>9,d} "
        f"branch={row['mean_branch']}/{row['max_branch']} "
        f"TT={row['tt_hits']}/{row['tt_stores']}/{row['tt_cutoffs']} "
        f"{row['time_s']:7.3f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument(
        "--t", type=float, default=30.0,
        help="time limit in seconds per configuration (default: 30)",
    )
    parser.add_argument(
        "--rule", choices=("basic", "psk", "both"), default="both",
        help="which ko rule to benchmark (default: both)",
    )
    parser.add_argument(
        "--progress-interval", type=float, default=5.0,
        help="heartbeat interval in seconds; 0 disables progress output",
    )
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--cycle-rule", choices=("prune", "draw"), default="draw",
        help=(
            "basic-ko search convention: draw uses exact state-graph solving "
            "(default); prune uses same-turn path-local leaf pruning"
        ),
    )
    parser.add_argument("--tt", action="store_true", help="enable the history-aware TT")
    args = parser.parse_args()

    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.t <= 0:
        parser.error("--t must be positive")
    if args.progress_interval < 0:
        parser.error("--progress-interval must be non-negative")

    rules = ("basic", "psk") if args.rule == "both" else (args.rule,)
    total_configurations = len(rules) * args.n
    rows = []
    number = 0

    for rule in rules:
        for n in range(1, args.n + 1):
            number += 1
            label = args.cycle_rule if rule == "basic" else "-"
            print(
                f"starting {number}/{total_configurations}: "
                f"n={n} {rule} {label} (limit {args.t:g}s)",
                flush=True,
            )
            row = run_one(
                n=n,
                rule=rule,
                seconds=args.t,
                cycle_rule=args.cycle_rule,
                use_tt=args.tt,
                progress_interval_s=args.progress_interval,
            )
            rows.append(row)
            print(format_row(row), flush=True)

    if args.csv:
        with args.csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv} ({len(rows)} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
