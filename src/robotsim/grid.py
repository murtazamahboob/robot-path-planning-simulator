"""Grid world: occupancy maps, seeded scenarios, collision helpers.

The world is a 2D occupancy grid. 1 = occupied (wall/obstacle), 0 = free.
All scenarios are synthetic and deterministic — no real maps, no robot
hardware, no external data.
"""

from __future__ import annotations

import numpy as np

FREE = 0
OCCUPIED = 1

# 8-connected moves: (drow, dcol, cost)
MOVES = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, 1.4142135623730951), (-1, 1, 1.4142135623730951),
    (1, -1, 1.4142135623730951), (1, 1, 1.4142135623730951),
]


class Grid:
    """An occupancy grid with bounds- and corner-safe neighbour queries."""

    def __init__(self, cells: np.ndarray):
        cells = np.asarray(cells, dtype=np.int8)
        if cells.ndim != 2:
            raise ValueError("grid must be 2D")
        self.cells = cells
        self.rows, self.cols = cells.shape

    @classmethod
    def empty(cls, rows: int, cols: int, border: bool = True) -> "Grid":
        cells = np.zeros((rows, cols), dtype=np.int8)
        if border:
            cells[0, :] = cells[-1, :] = OCCUPIED
            cells[:, 0] = cells[:, -1] = OCCUPIED
        return cls(cells)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_free(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and self.cells[r, c] == FREE

    def set(self, r: int, c: int, value: int) -> None:
        self.cells[r, c] = value

    def copy(self) -> "Grid":
        return Grid(self.cells.copy())

    def neighbours(self, r: int, c: int):
        """Yield (nr, nc, cost) for legal moves. Diagonal moves may not
        cut through a corner: both orthogonal neighbours must be free."""
        for dr, dc, cost in MOVES:
            nr, nc = r + dr, c + dc
            if not self.is_free(nr, nc):
                continue
            if dr != 0 and dc != 0:
                if not (self.is_free(r + dr, c) and self.is_free(r, c + dc)):
                    continue
            yield nr, nc, cost

    def path_is_collision_free(self, path) -> bool:
        """Every cell on the path is free and consecutive cells are legal
        moves (adjacent, no corner cutting)."""
        for i, (r, c) in enumerate(path):
            if not self.is_free(r, c):
                return False
            if i:
                pr, pc = path[i - 1]
                if max(abs(r - pr), abs(c - pc)) != 1:
                    return False
                if r != pr and c != pc:
                    if not (self.is_free(pr, c) and self.is_free(r, pc)):
                        return False
        return True

    def line_of_sight(self, a, b) -> bool:
        """Bresenham line between cell centres stays in free cells."""
        (r0, c0), (r1, c1) = a, b
        dr, dc = abs(r1 - r0), abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc = 1 if c0 < c1 else -1
        err = dr - dc
        r, c = r0, c0
        while True:
            if not self.is_free(r, c):
                return False
            if (r, c) == (r1, c1):
                return True
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc

    def occupied_count(self) -> int:
        return int((self.cells == OCCUPIED).sum())


def _rect(cells, r0, c0, r1, c1):
    cells[r0:r1 + 1, c0:c1 + 1] = OCCUPIED


def scenario_warehouse() -> tuple[Grid, tuple, tuple]:
    """Warehouse aisles: shelf blocks with gaps. Start bottom-left,
    goal top-right."""
    g = Grid.empty(30, 40)
    for r0 in (5, 12, 19):
        _rect(g.cells, r0, 6, r0 + 2, 16)
        _rect(g.cells, r0, 22, r0 + 2, 33)
    g.set(13, 12, FREE)  # a gap through the middle shelf
    return g, (27, 3), (3, 36)


def scenario_office() -> tuple[Grid, tuple, tuple]:
    """Office: rooms separated by walls with door gaps."""
    g = Grid.empty(26, 36)
    _rect(g.cells, 1, 12, 24, 12)
    _rect(g.cells, 1, 24, 24, 24)
    _rect(g.cells, 12, 1, 12, 11)
    _rect(g.cells, 12, 25, 12, 34)
    for r, c in [(6, 12), (20, 12), (6, 24), (20, 24), (12, 6), (12, 30)]:
        g.set(r, c, FREE)  # doors
    return g, (22, 3), (3, 32)


def _reachable(grid: Grid, start, goal) -> bool:
    """Breadth-first connectivity check (used to guarantee solvable mazes)."""
    seen = {start}
    frontier = [start]
    while frontier:
        nxt = []
        for r, c in frontier:
            if (r, c) == goal:
                return True
            for nr, nc, _ in grid.neighbours(r, c):
                if (nr, nc) not in seen:
                    seen.add((nr, nc))
                    nxt.append((nr, nc))
        frontier = nxt
    return goal in seen


def scenario_maze(seed: int = 7) -> tuple[Grid, tuple, tuple]:
    """Seeded random maze (recursive division). Every wall gets a gap, and
    the layout is verified solvable with a BFS check — if a division ever
    seals the goal off, the next seed is tried, so the returned maze is
    always connected and still deterministic for a given base seed."""
    start, goal = (27, 2), (2, 36)
    for attempt in range(50):
        rng = np.random.default_rng(seed + attempt)
        g = Grid.empty(29, 39)

        def divide(r0, c0, r1, c1):
            if r1 - r0 < 4 or c1 - c0 < 4:
                return
            if (r1 - r0) >= (c1 - c0):
                wall_r = int(rng.integers(r0 + 2, r1 - 1))
                gap_c = int(rng.integers(c0 + 1, c1))
                _rect(g.cells, wall_r, c0, wall_r, c1)
                g.set(wall_r, gap_c, FREE)
                divide(r0, c0, wall_r - 1, c1)
                divide(wall_r + 1, c0, r1, c1)
            else:
                wall_c = int(rng.integers(c0 + 2, c1 - 1))
                gap_r = int(rng.integers(r0 + 1, r1))
                _rect(g.cells, r0, wall_c, r1, wall_c)
                g.set(gap_r, wall_c, FREE)
                divide(r0, c0, r1, wall_c - 1)
                divide(r0, wall_c + 1, r1, c1)

        divide(1, 1, 27, 37)
        g.set(*start, FREE)
        g.set(*goal, FREE)
        if _reachable(g, start, goal):
            return g, start, goal
    raise RuntimeError("could not generate a connected maze in 50 attempts")


SCENARIOS = {
    "warehouse": scenario_warehouse,
    "office": scenario_office,
    "maze": scenario_maze,
}
