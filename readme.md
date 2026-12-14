# Linear Go solver

A research implementation for 1 x n Go, with separate treatment of basic ko
and positional superko (PSK).

## Rules implemented by the engine

- Black maximizes `black_area - white_area`; White minimizes it.
- Chinese area scoring, no komi.
- Suicide is illegal.
- Basic ko prohibits recreating the board immediately before the previous
  placement; a pass clears the basic-ko prohibition.
- PSK prohibits a non-pass move from recreating any board in the recorded
  history. Passes remain legal and are recorded.
- Two consecutive passes end the game. Stones are treated as alive at scoring.

## Two different basic-ko search conventions

These are deliberately separate and must not be conflated.

### `cycle_rule="prune"`: path-local same-turn pruning

The complete state is `(board, turn, ko position, consecutive pass count)`.
If that exact state appears again on the current recursion path, the repeated
leaf returns a `LOOP` sentinel. Its parent skips that child. If every child is
skipped, that parent is scored as a draw. An opposite-turn repetition is not
pruned.

This is the project's specified search-tree pruning convention. It is not a
change to the legal moves of Go.

### `cycle_rule="draw"`: exact finite state-graph minimax

The solver enumerates each reachable complete basic-ko state once and stores
all legal transitions. It then solves the finite directed game graph using
threshold reachability / safety fixed points. Infinite play is assigned score
zero. This exactly solves the *draw-on-cycle* convention without repeatedly
searching transposed paths.

This is intentionally not described as equivalent to path-local same-turn
pruning. It is the fast exact graph mode that returns the 1 x 5 value 0 under
the infinite-play-is-draw convention.

The graph state key is `(board, turn, ko position, consecutive pass count)`.
Capture totals and move count are not in this key because the project's
terminal area score depends only on the final board, and termination depends
on the consecutive-pass count.

## PSK

PSK remains on recursive alpha-beta search. Its transposition identity includes
the set of previously encountered boards because that set determines which
non-pass moves remain legal.

## Install and run

```bash
python3 -m pip install -e .
python3 -m pip install pytest
pytest -q
```

Fast exact basic-ko graph search (including 1 x 5):

```bash
python3 testrun.py --rule basic --n 6 --t 30
```

Your same-turn path-local pruning convention:

```bash
python3 testrun.py --rule basic --n 5 --t 30 --cycle-rule prune
```

PSK search:

```bash
python3 testrun.py --rule psk --n 5 --t 30
```

Full sweep and CSV:

```bash
python3 testrun.py --n 6 --t 30 --csv sweep.csv
```

The benchmark runner defaults to `--cycle-rule draw` for basic ko so that the
exact graph solver is used by default. Select `--cycle-rule prune` explicitly
to run the path-local pruning convention. The time limit applies separately to
each configuration. Progress heartbeats are printed every five seconds by
default; set `--progress-interval 0` to disable them.

Add `--tt` to enable the conservative history-aware transposition table for
recursive alpha-beta searches. The basic-ko state-graph solver already merges
identical graph states and does not need the recursive TT.

## Validation and research caveats

- `reference.exhaustive_minimax` is a slow no-alpha-beta/no-TT oracle for small
  boards and the path-local `prune` / recursive `draw` conventions.
- The exact graph result for basic-ko `draw` is a result under the explicit
  infinite-play-is-draw convention. Do not silently identify it with the
  project's path-local `prune` convention or with every detail of MIGOS II in
  van der Werf and Winands (2009).
- The graph result for 1 x 5 is 0. This is a validated result for graph-draw
  semantics, not proof that the same-turn-prune convention has value 0.
- The published 1 x 6 result is 1; this implementation's simple graph-draw
  convention should not be assumed to reproduce MIGOS II's long-cycle scoring
  merely because it matches 1 x 5.
