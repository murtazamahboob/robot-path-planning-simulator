"""Scenario runner and benchmark: plan, drive, map, score.

`run_scenario` plans with the chosen planner, drives the path (plus the
return leg, so loop closure gets exercised), runs SLAM over the drive,
and optionally drops a dynamic obstacle mid-mission to force a replan.
`benchmark` runs every scenario x planner combination and returns a
plain dict suitable for JSON export. All randomness is seeded.
"""

from __future__ import annotations

from .grid import SCENARIOS
from .planners import astar, dijkstra, path_cost, rrt, run_with_replanning
from .slam import map_iou, run_slam

PLANNERS = {"astar": astar, "dijkstra": dijkstra, "rrt": rrt}


def _plan(name: str, grid, start, goal, seed: int):
    if name == "rrt":
        return rrt(grid, start, goal, seed=seed)
    return PLANNERS[name](grid, start, goal)


def run_scenario(scenario: str = "warehouse", planner: str = "astar",
                 seed: int = 1, odom_noise: float = 0.15,
                 dynamic_obstacle: bool = False,
                 round_trip: bool = True) -> dict:
    """Run one full mission and return a JSON-serialisable report."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; "
                         f"choose from {sorted(SCENARIOS)}")
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; "
                         f"choose from {sorted(PLANNERS)}")
    grid, start, goal = SCENARIOS[scenario]()

    replans = 0
    blocked_events = 0
    if dynamic_obstacle:
        probe = astar(grid, start, goal)
        mid = probe.path[len(probe.path) // 2]
        mission = run_with_replanning(grid, start, goal, {5: [mid]})
        result = mission.result
        replans = result.replans
        blocked_events = len(mission.blocked_events)
        path = list(result.path) if result.found else []
        expanded = result.expanded
    else:
        result = _plan(planner, grid, start, goal, seed)
        path = list(result.path) if result.found else []
        expanded = result.expanded

    report = {
        "scenario": scenario,
        "planner": planner,
        "seed": seed,
        "found": bool(path),
        "path_cost": round(path_cost(path), 3) if path else None,
        "path_cells": len(path),
        "expanded": expanded,
        "collision_free": grid.path_is_collision_free(path) if path else False,
        "replans": replans,
        "blocked_events": blocked_events,
    }
    if not path:
        report["slam"] = None
        return report

    drive = list(path)
    if round_trip:
        back = astar(grid, goal, start)
        if back.found:
            drive = drive + back.path[1:]
    slam = run_slam(grid, drive, seed=seed, odom_noise=odom_noise)
    scores = map_iou(slam.built_map, grid)
    report["slam"] = {
        "observed_cells": scores["observed"],
        "map_accuracy": round(scores["accuracy"], 4),
        "occupied_iou": round(scores["occupied_iou"], 4),
        "loop_closures": slam.loop_closures,
        "max_drift_before_closure": round(slam.drift_before_closure, 3),
        "scans": slam.scans,
    }
    return report


def benchmark(seed: int = 1) -> dict:
    """Every scenario x planner, plus one replanning mission per scenario."""
    rows = []
    for scenario in SCENARIOS:
        for planner in PLANNERS:
            rows.append(run_scenario(scenario, planner, seed=seed))
        rows.append(run_scenario(scenario, "astar", seed=seed,
                                 dynamic_obstacle=True))
    return {"seed": seed, "runs": rows}
