"""Path planners from scratch: A*, Dijkstra, RRT, and replanning.

Every planner returns a PlanResult with the path, its cost and the number
of nodes expanded, so planners can be compared honestly on the same grid.
A* with an admissible octile heuristic returns the same optimal cost as
Dijkstra while expanding fewer nodes — the tests assert both facts.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .grid import Grid

SQRT2 = math.sqrt(2.0)


@dataclass
class PlanResult:
    path: list | None          # list of (row, col), start..goal, or None
    cost: float                # path cost (inf if no path)
    expanded: int              # nodes expanded / samples taken
    planner: str = ""
    replans: int = 0

    @property
    def found(self) -> bool:
        return self.path is not None


def octile(a, b) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (SQRT2 - 1.0) * min(dr, dc)


def _reconstruct(parent: dict, goal) -> list:
    path = [goal]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    return list(reversed(path))


def _search(grid: Grid, start, goal, heuristic) -> PlanResult:
    if not grid.is_free(*start) or not grid.is_free(*goal):
        return PlanResult(None, math.inf, 0)
    dist = {start: 0.0}
    parent = {}
    heap = [(heuristic(start, goal), 0.0, start)]
    closed = set()
    expanded = 0
    while heap:
        _, g_cost, node = heapq.heappop(heap)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        if node == goal:
            return PlanResult(_reconstruct(parent, goal), g_cost, expanded)
        for nr, nc, step in grid.neighbours(*node):
            nb = (nr, nc)
            ng = g_cost + step
            if ng < dist.get(nb, math.inf):
                dist[nb] = ng
                parent[nb] = node
                heapq.heappush(heap, (ng + heuristic(nb, goal), ng, nb))
    return PlanResult(None, math.inf, expanded)


def astar(grid: Grid, start, goal) -> PlanResult:
    res = _search(grid, start, goal, octile)
    res.planner = "astar"
    return res


def dijkstra(grid: Grid, start, goal) -> PlanResult:
    res = _search(grid, start, goal, lambda a, b: 0.0)
    res.planner = "dijkstra"
    return res


def rrt(grid: Grid, start, goal, seed: int = 0, max_samples: int = 20000,
        step_cells: int = 3) -> PlanResult:
    """Plain RRT over grid cells with line-of-sight steering.
    Deterministic for a given seed. The returned path is rasterised back
    to adjacent cells (see `shortcut_smooth` for optional smoothing).
    The maze scenario needs several thousand samples, hence the generous
    default budget."""
    rng = np.random.default_rng(seed)
    if not grid.is_free(*start) or not grid.is_free(*goal):
        return PlanResult(None, math.inf, 0, "rrt")
    nodes = [start]
    parent = {start: None}
    samples = 0
    found = None
    while samples < max_samples:
        samples += 1
        if samples % 10 == 0:
            target = goal  # goal bias every 10th sample
        else:
            target = (int(rng.integers(0, grid.rows)),
                      int(rng.integers(0, grid.cols)))
        nearest = min(nodes, key=lambda n: (n[0] - target[0]) ** 2
                      + (n[1] - target[1]) ** 2)
        # steer: walk from nearest toward target up to step_cells
        node = nearest
        for _ in range(step_cells):
            dr = (target[0] > node[0]) - (target[0] < node[0])
            dc = (target[1] > node[1]) - (target[1] < node[1])
            if dr == 0 and dc == 0:
                break
            cand = (node[0] + dr, node[1] + dc)
            if not grid.is_free(*cand):
                break
            if dr and dc and not (grid.is_free(node[0] + dr, node[1])
                                  and grid.is_free(node[0], node[1] + dc)):
                break
            if cand not in parent:
                parent[cand] = node
                nodes.append(cand)
            node = cand
            if node == goal:
                found = node
                break
        if found is None and grid.line_of_sight(node, goal) \
                and max(abs(node[0] - goal[0]), abs(node[1] - goal[1])) <= step_cells:
            if goal not in parent:
                parent[goal] = node
                nodes.append(goal)
            found = goal
        if found is not None:
            break
    if found is None:
        return PlanResult(None, math.inf, samples, "rrt")
    path = _reconstruct({k: v for k, v in parent.items() if v is not None},
                        found)
    path = _densify(grid, path)
    cost = path_cost(path)
    return PlanResult(path, cost, samples, "rrt")


def _densify(grid: Grid, path: list) -> list:
    """Insert intermediate cells so consecutive cells are adjacent legal
    moves. Each gap is closed with an optimal A* connect, which is
    guaranteed collision-free (no corner cutting) and never costs more
    than the subpath it replaces."""
    out = [path[0]]
    for nxt in path[1:]:
        cur = out[-1]
        if max(abs(nxt[0] - cur[0]), abs(nxt[1] - cur[1])) <= 1:
            if cur != nxt:
                out.append(nxt)
            continue
        seg = _search(grid, cur, nxt, octile)
        if seg.found:
            out.extend(seg.path[1:])
        else:  # pragma: no cover - waypoints come from a real path
            out.append(nxt)
    return out


def path_cost(path) -> float:
    total = 0.0
    for a, b in zip(path, path[1:]):
        total += SQRT2 if a[0] != b[0] and a[1] != b[1] else 1.0
    return total


def shortcut_smooth(grid: Grid, path: list) -> list:
    """Greedy line-of-sight shortcutting; never increases cost."""
    if len(path) < 3:
        return list(path)
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not grid.line_of_sight(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return _densify(grid, out)


@dataclass
class ReplanMission:
    """Follow a path; when a dynamic obstacle blocks it, replan from the
    robot's current cell on the updated grid (D*-style incremental
    replanning, implemented honestly as a fresh A* on the known map)."""
    result: PlanResult = field(default=None)
    trajectory: list = field(default_factory=list)
    blocked_events: list = field(default_factory=list)


def run_with_replanning(grid: Grid, start, goal, dynamic_obstacles: dict,
                        planner=astar) -> ReplanMission:
    """dynamic_obstacles: {step_index: [(r, c), ...]} cells that become
    occupied at that step of the mission. The robot replans whenever its
    remaining path crosses a newly occupied cell."""
    known = grid.copy()
    mission = ReplanMission()
    res = planner(known, start, goal)
    if not res.found:
        mission.result = res
        return mission
    path = list(res.path)
    pos = start
    mission.trajectory.append(pos)
    total_expanded = res.expanded
    replans = 0
    step = 0
    idx = 0
    while pos != goal:
        step += 1
        if step in dynamic_obstacles:
            for cell in dynamic_obstacles[step]:
                known.set(cell[0], cell[1], 1)
            remaining = path[idx:]
            if any(known.cells[r, c] == 1 for r, c in remaining):
                mission.blocked_events.append(
                    (step, [c for c in remaining if known.cells[c] == 1]))
                res2 = planner(known, pos, goal)
                replans += 1
                total_expanded += res2.expanded
                if not res2.found:
                    mission.result = PlanResult(None, math.inf,
                                                total_expanded, "replan",
                                                replans)
                    return mission
                path = list(res2.path)
                idx = 0
        idx += 1
        if idx >= len(path):
            break
        pos = path[idx]
        mission.trajectory.append(pos)
        if step > 10000:  # safety bound; scenarios finish far earlier
            break
    mission.result = PlanResult(mission.trajectory,
                                path_cost(mission.trajectory),
                                total_expanded, "replan", replans)
    return mission
