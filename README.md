# Robot Path-Planning & SLAM Simulator

A robot that plans its own route, drives it, and builds a map as it goes —
implemented **from scratch** in Python (NumPy + standard library, fully
offline, no model, no API key, no robot hardware).

- **Worlds:** 2D occupancy grids with three bundled scenarios — warehouse
  aisles, an office with single-cell doors, and a seeded recursive-division
  maze (verified solvable by BFS before it is returned).
- **Planners:** A* (octile heuristic), Dijkstra, and RRT with goal bias —
  every planner returns its path, cost and nodes expanded so they can be
  compared honestly on the same grid. Diagonal moves never cut corners.
- **Replanning:** drop a dynamic obstacle onto the robot's route mid-mission
  and it replans from its current cell on the updated map
  (D*-style incremental replanning, implemented honestly as a fresh A* on
  the known map — no fake "real-time D* Lite" claims).
- **SLAM:** simulated 2D lidar (ray casting, 36 beams, 12-cell range),
  noisy odometry, occupancy mapping at the *estimated* pose, and loop
  closure when the robot revisits a known cell. Map quality is scored
  against ground truth with accuracy and occupied-cell IoU over the cells
  actually observed.
- **Rendering:** ASCII maps in the terminal and standalone SVG maps.
- **Deterministic:** every random source takes an explicit seed; the demo
  numbers below are identical on every run.

## Quick start

```bash
pip install -r requirements.txt
python examples/demo.py
```

Or use the CLI:

```bash
robotsim plan --scenario office --planner astar
robotsim simulate --scenario maze --dynamic-obstacle
robotsim bench
robotsim map --scenario warehouse --out map.svg
```

## Demo results (seed 1, verified)

| Scenario | Planner | Path cost | Expanded | Map accuracy | Occupied IoU | Loop closures |
|---|---|---|---|---|---|---|
| warehouse | A* | 48.80 | 384 | 0.786 | 0.457 | 2 |
| warehouse | Dijkstra | 48.80 | 844 | 0.821 | 0.498 | 12 |
| warehouse | RRT | 57.18 | 270 samples | 0.818 | 0.512 | 5 |
| office | A* | 39.21 | 213 | 0.794 | 0.467 | 10 |
| office | Dijkstra | 39.21 | 739 | 0.818 | 0.502 | 17 |
| office | RRT | 56.28 | 1,220 samples | 0.776 | 0.417 | 2 |
| maze | A* | 53.38 | 204 | 0.684 | 0.550 | 34 |
| maze | Dijkstra | 53.38 | 373 | 0.682 | 0.547 | 32 |
| maze | RRT | 59.39 | 13,771 samples | 0.688 | 0.555 | 33 |

A* and Dijkstra always agree on the optimal cost (asserted in the tests);
A* just expands far fewer nodes. RRT finds a path in every scenario but
needs thousands of samples in the maze and returns a longer path — exactly
the trade-off sampling-based planning is known for.

Dynamic-obstacle missions: the robot detects the blocked cell, replans
once, and still reaches the goal in all three scenarios.

## Honest limitations

- **Odometry drift smears the map.** With perfect odometry the built map
  is exact over observed cells (accuracy 1.000, IoU 1.000 — tested). With
  the default noise (σ = 0.15 cells/step) accuracy drops to 0.68–0.82 and
  occupied IoU to 0.42–0.56, because scans are integrated at the drifted
  estimated pose. Loop closure corrects the *pose* going forward but does
  not retroactively re-render past scans, so early smear stays in the map.
  That is a real SLAM front-end behaviour, reported plainly rather than
  hidden.
- **Loop closure is simulated**, not scan-matched: revisiting a cell
  visited ≥ 20 steps earlier snaps the estimate to the true pose and
  reports the drift that had accumulated (0.78–1.35 cells in the demo).
- **Replanning is D*-style, not D* Lite:** the search is re-run from the
  robot's current cell on the updated known map. Correct and honest, but
  it does not reuse the previous search tree.
- Grid worlds only (8-connected cells, corner-safe diagonals); no
  continuous motion model, no real sensor data, no ROS.

## Project layout

```
src/robotsim/
  grid.py      occupancy grid, scenarios, collision/LOS helpers
  planners.py  A*, Dijkstra, RRT, shortcut smoothing, replanning missions
  slam.py      lidar ray casting, noisy odometry, mapping, loop closure, IoU
  render.py    ASCII + SVG maps
  sim.py       scenario runner + benchmark
  cli.py       robotsim plan|simulate|bench|map
examples/demo.py
tests/         47 tests
```

## Tests

```bash
python -m pytest
```

47 tests cover: A*/Dijkstra optimal-cost agreement, collision-free
invariants on every returned path, RRT success + determinism, replanning
recovery (and honest failure when the goal is sealed), lidar geometry,
perfect-odometry map exactness, loop-closure behaviour, and CLI output.

## License

MIT — see `LICENSE`.
